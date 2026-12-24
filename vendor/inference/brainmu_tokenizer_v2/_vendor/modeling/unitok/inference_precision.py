"""Explicit FP32 matmul and attention semantics for the public encoding interface."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import RLock

import torch


_precision_lock = RLock()
_sdpa_policy = ContextVar("brainmu_tokenizer_sdpa_policy", default=None)


@contextmanager
def ieee_matmul_context():
    """Restore caller precision even on error, including nested API calls.

    PyTorch's matmul precision is process-global. Serialize this interface's
    calls; callers must not change that global policy from unrelated threads
    during inference. Autocast stays caller-owned; the public-encode convolution pin in
    ``cnn_fp32_context`` is bounded by the same lock.
    This context is deliberately absent from the training forward path.

    The lock serializes every guarded public interface call, ``encode`` and ``decode``
    alike. Training ``forward`` does not take it and can run concurrently in another thread
    while the global policy is temporarily changed here, so the same rule covers the
    public-encode math-SDPA pin (``sdpa_policy_context``): do not train or change the global
    precision policy concurrently with public interface calls in one process. Nothing here
    is thread-local.
    """
    with _precision_lock:
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('highest')
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


def ieee_matmul(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with ieee_matmul_context():
            return function(*args, **kwargs)
    return wrapped


_PUBLIC_ENCODE_PRECISION_CONTRACT_V1 = "cnn_tokens_fp32_v1"
_PUBLIC_ENCODE_PRECISION_CONTRACT = "cnn_tokens_fp32_v2"
_PUBLIC_ENCODE_SDPA_BACKEND = "math"
_SUPPORTED_SDPA_POLICIES = ("math",)
_SUPPORTED_PRECISION_CONTRACTS = (_PUBLIC_ENCODE_PRECISION_CONTRACT_V1,
                                  _PUBLIC_ENCODE_PRECISION_CONTRACT)


def encode_precision_policy(*, contract=None):
    """The declared public-encode precision policy, bound into the asset spec.

    ``contract`` lets a reviewed migration re-derive the exact document that an older
    contract carried, without mutating the live policy. The live contract is
    ``cnn_tokens_fp32_v2``; ``cnn_tokens_fp32_v1`` is the retained legacy document and
    differs only in the stem cuDNN convolution pin.

    Scope of each stage inside ``Tokenizer.encode``:

    * the CNN stem is forced to FP32 for every caller, FP32 or BF16;
    * v2 disables TF32 for the stem's cuDNN convolutions. The legacy v1 policy
      preserves the caller's cuDNN setting.
    * the transformer (alignment, RoPE, CLS, the 24 blocks and the encoder norm) keeps the
      caller's autocast policy;
    * the quantization projection and quantizer were already an explicit FP32 scope before
      this contract and are unchanged — they are not the caller's autocast either;
    * attention inside this one public call is pinned to the explicit math backend.

    Every rule above is encode-only. The public ``decode`` enters none of these contexts and
    keeps its own stage scopes, but it holds the same ``ieee_matmul`` lock, so it is serialized
    against public ``encode``. Training ``forward`` is the path that holds neither the lock nor
    the contexts; it must not run concurrently with public interface calls in one process.
    """
    contract = _PUBLIC_ENCODE_PRECISION_CONTRACT if contract is None else contract
    if contract not in _SUPPORTED_PRECISION_CONTRACTS:
        raise ValueError(f"unsupported public encode precision contract {contract!r}")
    pin = contract == _PUBLIC_ENCODE_PRECISION_CONTRACT
    policy = dict(contract=contract,
                applies_to="tokenizer_public_encode_only",
                cnn_tokens="float32",
                cnn_force_float32=True,
                cnn_scope="cnn_stem_only",
                transformer="caller_autocast",
                quantization_projection_and_quantizer="existing_float32_scope",
                sdpa_backend=_PUBLIC_ENCODE_SDPA_BACKEND,
                sdpa_scope="public_encode_call_only",
                sdpa_mechanism="torch.nn.attention.sdpa_kernel([MATH])_restored_and_bounded_by_the_ieee_matmul_lock",
                sdpa_enforcement="process_global_flags_serialized_by_the_ieee_matmul_lock",
                thread_local_isolation="not_claimed_context_var_only_publishes_the_requested_policy",
                concurrency_requirement=("public_interface_calls_are_serialized; callers must not "
                                        "run training forward or change global matmul/sdpa"
                                        + ("/cuDNN" if pin else "")
                                        + " policy from another thread of the same process"),
                batch_shape_invariance="not_claimed_math_backend_only_closes_the_measured_fp32_id_gate",
                scope="per_encode_call_context_manager_over_cnn_stem_only",
                training_forward="caller_owned_unchanged_not_locked_do_not_run_concurrently",
                decode="caller_owned_unchanged_serialized_by_ieee_matmul_lock",
                device="encode_input_device")
    if pin:
        policy["batch_shape_invariance"] = "not_claimed_fp32_stem_and_math_backend_do_not_guarantee_batch_shape_independence"
        policy["cnn_convolution_tf32"] = "disabled"
        policy["cnn_convolution_scope"] = "cnn_stem_only"
        policy["cnn_convolution_mechanism"] = ("torch.backends.cudnn.allow_tf32_saved_and_restored_by_"
                                              "cnn_fp32_context_inside_the_ieee_matmul_lock")
    return policy


def sdpa_policy():
    """The SDPA backend policy active for the current call, or ``None`` for caller default."""
    return _sdpa_policy.get()


@contextmanager
def sdpa_policy_context(policy):
    """Force one explicit SDPA backend for the enclosed attention calls only.

    ``torch.nn.attention.sdpa_kernel`` flips torch's **process-global** backend selection.
    This context is entered inside the per-interface lock that ``ieee_matmul`` already holds
    for ``Tokenizer.encode``, so:

    * no other public brainkernel interface call can be inside SDPA while the policy is
      active, and the caller's selection is restored before the lock is released, including
      on error;
    * **the same limitation as ``ieee_matmul`` applies**: the lock only serializes guarded
      public interface calls. Public ``decode`` takes the same lock (so it is serialized
      against ``encode``) but does not enter this context; training ``forward`` and any other
      code that takes neither keep running in their own threads, and a concurrent trainer in
      the same process would observe the pinned global flags. Callers therefore must not
      train or change the global matmul/SDPA policy concurrently with public interface calls
      in one process.

    The ContextVar only publishes which policy the current call requested; it does **not**
    make SDPA selection thread-local and no such isolation is claimed.

    Even with the math backend, the batch shape may affect MLP and GEMM output.
    """
    if policy not in _SUPPORTED_SDPA_POLICIES:
        raise ValueError(f"unsupported SDPA backend policy {policy!r}")
    from torch.nn.attention import SDPBackend, sdpa_kernel
    token = _sdpa_policy.set(policy)
    try:
        with sdpa_kernel([SDPBackend.MATH]):
            yield
    finally:
        _sdpa_policy.reset(token)


@contextmanager
def cnn_fp32_context(device):
    """Run one encoder stem in FP32 with cuDNN TF32 off, then restore the caller exactly.

    This is the scope of the public encode precision policy: the CNN stem produces
    tokens in FP32 for every call, whether the caller selected FP32 or BF16. Only the
    stem is covered; the transformer and every other stage keep the caller's autocast
    policy. The override is a per-call context and never mutates class or instance state,
    so the training ``forward`` and the training-time discriminator path are untouched.

    Eligible CUDA convolutions can still use TF32 when autocast is disabled.
    The stem scope therefore pins the caller-visible legacy flag
    ``torch.backends.cudnn.allow_tf32`` to ``False``. The previous value is read inside the
    scope -- never assumed to be ``True`` -- and is restored on normal exit and on exception,
    so nested entry returns the outer state exactly.

    That flag is process-global, exactly like the matmul and SDPA pins, so the same
    concurrency rule applies. This context re-enters the reentrant lock that ``ieee_matmul``
    already holds for ``encode`` (a no-op there), so the pin never overlaps another guarded
    public interface call and never leaks past the stem. Code that takes neither lock -- the
    training ``forward`` in another thread -- would still observe the pinned global flags, so
    do not train concurrently in the same process. Off CUDA the context is autocast-only: no
    cuDNN convolution scope exists, and the caller's flags are left exactly as they were.
    """
    device_type = device.type if hasattr(device, "type") else str(device)
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CNN FP32 encode policy selected CUDA on a host without CUDA")
    if device_type != "cuda":
        with torch.autocast(device_type=device_type, enabled=False):
            yield
        return
    with _precision_lock:
        previous_convolution_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.autocast(device_type=device_type, enabled=False):
                yield
        finally:
            torch.backends.cudnn.allow_tf32 = previous_convolution_tf32
