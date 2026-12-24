import torch
from torch.nn import functional as F
from torch import nn


class NormalizedEmbedding(nn.Embedding):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        # self.norm_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, idx):
        return F.embedding(
            idx, F.normalize(self.weight, dim=1), self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse
        )

    def get_norm_weight(self):
        return F.normalize(self.weight, dim=1)


class ResConv(nn.Conv2d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3 if quant_resi < 0 else 1
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks // 2)
        self.resi_ratio = abs(quant_resi)

    def forward(self, h_BChw):
        return h_BChw.mul(1 - self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        vocab_width: int,
        beta: float = 0.25,
    ):
        super().__init__()
        self.beta = beta
        self.vocab_size = vocab_size
        self.vocab_width = vocab_width
        self.codebook = NormalizedEmbedding(self.vocab_size, self.vocab_width)

    def init_vocab(self, eini: float):
        if eini > 0:
            nn.init.trunc_normal_(self.codebook.weight.data, std=eini)
        elif eini < 0:
            base = self.vocab_width ** -0.5
            base /= 36
            self.codebook.weight.data.uniform_(-abs(eini) * base, abs(eini) * base)

    def extra_repr(self) -> str:
        return f'beta={self.beta:g}'

    def forward(self, features):
        B, L, C = features.shape
        features = features.reshape(-1, C)
        # Keep features and the codebook on the same device.
        codebook_device = next(self.codebook.parameters()).device
        features = features.to(codebook_device)
        features = F.normalize(features, dim=-1).float()
        codebook_embed = self.codebook.get_norm_weight()
        indices = torch.argmax(features.detach() @ codebook_embed.T, dim=1)
        features_hat = self.codebook(indices)

        # calc loss
        vq_loss = F.mse_loss(features_hat.detach(), features).mul_(self.beta) + F.mse_loss(features_hat,
                                                                                           features.detach())
        # Preserve the selected codebook value exactly in the forward pass while
        # retaining the straight-through gradient for ``features``.  The usual
        # ``features + (features_hat - features).detach()`` ordering performs a
        # subtract/add round trip in FP32; the tiny cancellation error is then
        # amplified by the tokenizer decoder and breaks the G1 packed-decode
        # equivalence gate.  ``features - features.detach()`` is exactly zero in
        # value and has unit gradient with respect to ``features``.
        features_hat = features_hat.detach() + (features - features.detach())

        # Return bincount as one-hot accumulator (not normalized)
        # This allows external code to accumulate counts across batches
        usage_counts = indices.bincount(minlength=self.vocab_size).float()

        return features_hat.view(B, L, C), vq_loss, usage_counts

    def f_to_idx(self, features):
        # FP32 operands alone do not disable the caller's autocast matmul.
        # Match the VQ scope used by tokenizer reconstruction training.
        codebook_device = next(self.codebook.parameters()).device
        with torch.autocast(device_type=codebook_device.type, enabled=False):
            features = features.to(device=codebook_device, dtype=torch.float32)
            B, L, C = features.shape
            features = features.reshape(-1, C)
            features = F.normalize(features, dim=-1).float()
            codebook_embed = self.codebook.get_norm_weight().float()
            indices = torch.argmax(features.detach() @ codebook_embed.T, dim=1)
            return indices.view(B, L)

    def idx_to_f(self, indices):
        """Look up codebook embeddings by index."""
        original_shape = indices.shape  # (B, L) or (B,)
        indices = indices.flatten()
        codebook_device = next(self.codebook.parameters()).device
        indices = indices.to(codebook_device)
        features = self.codebook(indices)  # Codebook lookup.
        return features.view(*original_shape, -1)  # (B, L, C) or (B, C)

def _validate_codebook_layout(vocab_size, vocab_width, num_codebooks):
    """Reject truncated vocabularies and feature blocks before creating weights."""
    for name, value in (("vocab_size", vocab_size), ("vocab_width", vocab_width), ("num_codebooks", num_codebooks)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if vocab_size % num_codebooks or vocab_width % num_codebooks:
        raise ValueError("Vocabulary size and feature width must be divisible by num_codebooks")


def _validate_quantizer_features(features, codebooks):
    width = sum(book.vocab_width for book in codebooks)
    if features.ndim != 3 or features.shape[-1] != width:
        raise ValueError(f"Quantizer features must have shape (B, L, {width}); no feature truncation is allowed")


class VectorQuantizerM(nn.Module):
    def __init__(
        self,
        vocab_size,
        vocab_width,
        beta=0.25,
        num_codebooks=16
    ):
        super().__init__()
        _validate_codebook_layout(vocab_size, vocab_width, num_codebooks)
        self.num_codebooks = num_codebooks
        self.vocab_size_per_codebook = vocab_size // num_codebooks
        self.codebooks = nn.ModuleList()
        for _ in range(num_codebooks):
            codebook = VectorQuantizer(
                vocab_size=self.vocab_size_per_codebook,
                vocab_width=vocab_width // num_codebooks,
                beta=beta,
            )
            self.codebooks.append(codebook)

    def init_vocab(self, eini: float):
        for codebook in self.codebooks:
            codebook.init_vocab(eini)

    def f_to_idx(self, features):
        indices = []
        _validate_quantizer_features(features, self.codebooks)
        chunk_size = features.shape[-1] // self.num_codebooks
        splited_features = features.split(chunk_size, dim=-1)
        target_device = None
        for i, codebook in enumerate(self.codebooks):
            # Keep all feature splits on the same device.
            codebook_device = next(codebook.codebook.parameters()).device
            if target_device is None:
                target_device = codebook_device
            splited_feature = splited_features[i].to(codebook_device)
            idx = codebook.f_to_idx(splited_feature)
            # Keep all indices on one device for stacking.
            if idx.device != target_device:
                idx = idx.to(target_device)
            indices.append(idx)
        indices = torch.stack(indices, dim=1)
        return indices

    def idx_to_f(self, indices):
        assert indices.shape[1] == self.num_codebooks
        latent_features = []
        target_device = None
        for i, codebook in enumerate(self.codebooks):
            sub_indices = indices[:, i].flatten(start_dim=1)
            # Keep index splits on the same device.
            codebook_device = next(codebook.codebook.parameters()).device
            if target_device is None:
                target_device = codebook_device
            sub_indices = sub_indices.to(codebook_device)
            latent_feature = codebook.codebook(sub_indices)
            # Keep latent features on one device for concatenation.
            if latent_feature.device != target_device:
                latent_feature = latent_feature.to(target_device)
            latent_features.append(latent_feature)
        latent_features = torch.cat(latent_features, dim=-1)
        return latent_features

    def forward(self, features):
        latent_features = []
        global_vq_loss = 0.
        # Collect usage_counts from all codebooks: (num_codebooks, vocab_size_per_codebook)
        all_usage_counts = []
        _validate_quantizer_features(features, self.codebooks)
        chunk_size = features.shape[-1] // self.num_codebooks
        splited_features = features.split(chunk_size, dim=-1)
        target_device = None
        for i, codebook in enumerate(self.codebooks):
            # Keep all feature splits on the same device.
            codebook_device = next(codebook.codebook.parameters()).device
            if target_device is None:
                target_device = codebook_device
            splited_feature = splited_features[i].to(codebook_device)
            latent_feature, vq_loss, usage_counts = codebook(splited_feature)
            # Keep latent features on one device for concatenation.
            if latent_feature.device != target_device:
                latent_feature = latent_feature.to(target_device)
            latent_features.append(latent_feature)
            global_vq_loss += vq_loss
            # Keep usage counts on one device for stacking.
            if usage_counts.device != target_device:
                usage_counts = usage_counts.to(target_device)
            all_usage_counts.append(usage_counts)
        latent_features = torch.cat(latent_features, dim=-1)
        global_vq_loss /= self.num_codebooks
        # Stack usage counts: (num_codebooks, vocab_size_per_codebook)
        usage_counts = torch.stack(all_usage_counts, dim=0)
        return latent_features, global_vq_loss, usage_counts
