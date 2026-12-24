"""brainmu_modality_registry_v1 maps species and modality to layout, canvas and operators.

Entries describe the physical meaning of the input. This module defines their structure, field values,
validation rules and token counts. data.registry loads entry values from data/registry/<species>.yaml.
The two layouts are grid_2d (C×T) and volume_4d (T×X×Y×Z). Remaining fields configure operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from math import prod
import math
from typing import Any, Iterator, Mapping

from .contracts import CONTRACT_IDS, ContractError, require, require_enum

CONTRACT = "brainmu_modality_registry_v1"

LAYOUTS = ("grid_2d", "volume_4d")
RESAMPLES = ("interp_antialias", "count_conserve", "none")
NORMALIZES = ("center_scale", "scale_only", "none", "global_brain", "voxel")
LOSSES = ("mse", "poisson")
ACTIVATIONS = ("identity", "exp")
REPRESENTATIONS = ("none", "static", "dynamic")
SHORTCUTS = ("conv", "max_pool", "avg_pool")
DECODER_HEADS = ("refined",)  # The older two-convolution head has been retired.

AUGMENTATIONS = (
    "rate",
    "window",
    "channel_subset",
    "channel_order",
    "spatial_crop",
    "noise",
    "scale",
    "time_mask",
    "cell_drop",
    "type_drop",
)
#: Channel augmentations apply only to grid_2d.
CHANNEL_AUGMENTATIONS = frozenset({"channel_subset", "channel_order", "type_drop"})
#: Scaling and adding noise would invalidate counts used by the Poisson head.
AMPLITUDE_AUGMENTATIONS = frozenset({"noise", "scale"})

#: accepts_groups uses the same unit vocabulary as brainmu_record_v1.
UNIT_CLASSES = ("V", "T", "T/m", "M", "Hz", "count", "dff", "au")

_ORDER_MODES = ("random", "as_recorded", "region_sort")

#: Window normalization. With window_norm_v1 the loader uses physical values to compute
#: one scale per row per window without session statistics. Policy none disables this step.
#: The voxel and global_brain fMRI modes continue to use voxel statistics.
WINDOW_NORM_POLICIES = ("window_norm_v1", "none")
#: Only these slot modes use window normalization. voxel, global_brain and none require policy none.
WINDOW_NORMALIZES = ("center_scale", "scale_only")
WINDOW_NORM_STATISTICS = ("std", "rms")


@dataclass(frozen=True, slots=True)
class WindowNormSpec:
    """Per-entry window normalization policy.

    ModalityEntry.window_norm_of derives centering and the statistic from each slot's normalize
    mode. SlotSpec stores only the mode.

    * basis=physical uses physical values directly, before session statistics.
    * scale=row computes each row's scale within its window.
    * The scale floor is max(floor_rel × median statistic across active rows
      in the same sensor group and slot, floor_abs). compute_std_floor supplies
      the absolute floor for each unit.
    * single_sample=group_rms uses the RMS about zero across all valid rows
      for static response windows (n_time=1). These windows have no time axis or centering.
    * per_variable_override applies only to behavior/continuous. Each variable's normalize
      field in behavior_variables.json overrides the default centering and statistic.
    """

    policy: str
    basis: str = "physical"
    scale: str = "row"
    floor_rel: float = 0.05
    floor_abs: str = "compute_std_floor"
    single_sample: str = "group_rms"
    per_variable_override: bool = False

    def validate(self, *, where: str) -> None:
        require_enum(self.policy, WINDOW_NORM_POLICIES, field="window_norm.policy", where=where)
        if self.policy != "none":
            # The contract table must include the policy ID.
            require(self.policy in CONTRACT_IDS, f"{where}: window_norm.policy={self.policy!r} is missing from CONTRACT_IDS")
        require_enum(self.basis, ("physical",), field="window_norm.basis", where=where)
        require_enum(self.scale, ("row",), field="window_norm.scale", where=where)
        require_enum(self.floor_abs, ("compute_std_floor",), field="window_norm.floor_abs", where=where)
        require_enum(self.single_sample, ("group_rms",), field="window_norm.single_sample", where=where)
        require(
            isinstance(self.floor_rel, (int, float)) and not isinstance(self.floor_rel, bool)
            and math.isfinite(self.floor_rel) and 0 < self.floor_rel < 1,
            f"{where}: window_norm.floor_rel must be strictly between 0 and 1, got {self.floor_rel!r}",
        )
        require(
            isinstance(self.per_variable_override, bool),
            f"{where}: window_norm.per_variable_override must be a bool, got {self.per_variable_override!r}",
        )
        if self.policy == "none":
            require(
                not self.per_variable_override,
                f"{where}: window_norm.policy=none forbids per_variable_override",
            )


@dataclass(frozen=True, slots=True)
class SlotWindowNorm:
    """Per-slot settings derived by ModalityEntry.window_norm_of and omitted from the registry.

    center subtracts the row mean for center_scale. The statistic determines row and group
    scales using standard deviation for centered rows and RMS about zero for uncentered rows.
    """

    center: bool
    statistic: str


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Input slot specification for in_channels > 1."""

    name: str
    #: sensor_group names assigned to this slot. Routing uses sensor_group independently of channel_type.
    sensor_groups: tuple[str, ...]
    resample: str
    normalize: str
    loss: str
    activation: str
    #: Starting loss weight for each slot (initially 1:1).
    loss_weight: float = 1.0
    #: Forbidden augmentations, e.g. noise and scaling for mouse calcium events in slot 1.
    forbid_augmentations: frozenset[str] = field(default_factory=frozenset)

    def validate(self, *, where: str) -> None:
        require_enum(self.resample, RESAMPLES, field="resample", where=where)
        require_enum(self.normalize, NORMALIZES, field="normalize", where=where)
        require_enum(self.loss, LOSSES, field="loss", where=where)
        require_enum(self.activation, ACTIVATIONS, field="activation", where=where)
        require(self.loss_weight > 0, f"{where}: loss_weight must be positive")
        require(
            not (set(self.forbid_augmentations) - set(AUGMENTATIONS)),
            f"{where}: unknown entries in forbid_augmentations {sorted(set(self.forbid_augmentations) - set(AUGMENTATIONS))}",
        )
        _check_operator_combo(
            resample=self.resample,
            normalize=self.normalize,
            loss=self.loss,
            activation=self.activation,
            where=where,
        )


def _check_operator_combo(*, resample: str, normalize: str, loss: str, activation: str, where: str) -> None:
    """Check that Poisson loss uses count_conserve and exp."""
    if loss == "poisson":
        require(
            resample == "count_conserve",
            f"{where}: loss=poisson requires resample=count_conserve, got {resample} (interpolation changes counts)",
        )
        require(activation == "exp", f"{where}: loss=poisson requires activation=exp, got {activation}")
    if activation == "exp":
        require(loss == "poisson", f"{where}: activation=exp requires Poisson loss, got loss={loss}")


@dataclass(frozen=True, slots=True)
class ModalityEntry:
    """A modality registry entry."""

    species: str
    modality: str
    layout: str
    #: grid_2d → (C_canvas, T_canvas), volume_4d → (T, X, Y, Z).
    canvas: tuple[int, ...]
    #: Total canvas-to-token stride. grid_2d uses (stride_c, stride_t), volume_4d uses (pt, px, py, pz).
    patch: tuple[int, ...]
    encoder_stem_stride: tuple[int, ...]
    encoder_stage_strides: tuple[tuple[int, ...], ...]
    resample: str
    normalize: str
    loss: str
    activation: str
    #: Per-view token limit. grid_2d derives the window from active rows at a fixed rate. Oversize volumes fail.
    max_tokens: int
    min_window_s: float
    #: Maps admitted sensor groups to units.
    accepts_groups: Mapping[str, str]
    rate_candidates: tuple[float, ...] = ()
    supported_rate_hz: tuple[float, ...] = ()
    mllm_rates: tuple[float, ...] = ()
    allowed_augmentations: frozenset[str] = field(default_factory=frozenset)
    in_channels: int = 1
    slots: tuple[SlotSpec, ...] = ()
    representation: str = "none"
    shortcut_downsample: str = "conv"
    decoder_head: str = "refined"
    detail_refiner: bool = False
    #: Reserve twice the canvas grid size. Out-of-range positions raise errors.
    position_capacity: tuple[int, ...] = ()
    #: Per-axis rope_axial base. 2D uses 50, fMRI uses 10/10.
    rope_base: tuple[float, ...] = ()
    channel_order_train: str = "random"
    channel_order_eval: str = "as_recorded"
    #: Maximum row blocks for inputs taller than the canvas. One disables splitting.
    auto_chunk_max_chunks: int = 1
    #: Optional scoring unit for the source metadata. The tokenizer ignores it.
    alignment_unit: str | None = None
    #: Entries sharing a stem group use the same stem and decoder head weights.
    stem_group: str = ""
    #: Required per-entry window normalization policy. Field ordering requires a default of None.
    #: validate() rejects that default. Each YAML entry must set its own policy.
    window_norm: WindowNormSpec | None = None
    notes: str = ""

    # --- Derived properties -------------------------------------------------------

    @property
    def stem_key(self) -> str:
        """Return the weight key for the stem and decoder head. Matching keys share weights.

        With no stem_group, use the entry key for a separate stem.
        """
        return f"{self.species}/{self.stem_group}" if self.stem_group else self.key

    @property
    def key(self) -> str:
        return f"{self.species}/{self.modality}"

    @property
    def token_grid(self) -> tuple[int, ...]:
        return tuple(c // p for c, p in zip(self.canvas, self.patch, strict=True))

    @property
    def canvas_tokens(self) -> int:
        """Return canvas token capacity. The data layer counts valid cells per sample."""
        return prod(self.token_grid)

    @property
    def n_canvas_rows(self) -> int:
        require(self.layout == "grid_2d", f"{self.key}: n_canvas_rows requires grid_2d")
        return self.canvas[0]

    @property
    def n_canvas_time(self) -> int:
        return self.canvas[1] if self.layout == "grid_2d" else self.canvas[0]

    @property
    def cell_stride(self) -> tuple[int, ...]:
        return self.patch

    def window_seconds(self, rate_hz: float) -> float:
        """Return the duration of a full canvas at the given sampling rate."""
        require(rate_hz > 0, f"{self.key}: rate_hz must be positive")
        return self.n_canvas_time / rate_hz

    def slot_of(self, sensor_group: str) -> int:
        """Map sensor_group to input slot. Single-slot entries always use 0."""
        if self.in_channels == 1:
            require(
                sensor_group in self.accepts_groups,
                f"{self.key}: sensor_group={sensor_group!r} is outside accepts_groups {sorted(self.accepts_groups)}",
            )
            return 0
        for idx, slot in enumerate(self.slots):
            if sensor_group in slot.sensor_groups:
                return idx
        raise ContractError(
            f"{self.key}: sensor_group={sensor_group!r} has no slot "
            f"(declared groups {[s.sensor_groups for s in self.slots]})"
        )

    def slot_spec(self, slot: int) -> SlotSpec:
        """Return slot operators, synthesizing a single slot from top-level fields if necessary."""
        if self.in_channels == 1:
            return SlotSpec(
                name=self.modality,
                sensor_groups=tuple(self.accepts_groups),
                resample=self.resample,
                normalize=self.normalize,
                loss=self.loss,
                activation=self.activation,
            )
        return self.slots[slot]

    def window_norm_of(self, slot: int | str) -> SlotWindowNorm | None:
        """Return window normalization settings for a slot index or name, or None for policy=none.

        In single-slot entries, modality is the slot name. center_scale subtracts the mean
        and scales by standard deviation. scale_only uses RMS about zero without centering.
        For behavior/continuous, the vocabulary can override the entry defaults per variable.
        """
        spec = self.window_norm
        require(spec is not None, f"{self.key}: missing required window_norm")
        if spec.policy == "none":
            return None
        if isinstance(slot, str):
            names = [self.slot_spec(i).name for i in range(self.in_channels)]
            require(slot in names, f"{self.key}: unknown slot name {slot!r} (declared {names})")
            index = names.index(slot)
        else:
            require(
                isinstance(slot, int) and not isinstance(slot, bool) and 0 <= slot < self.in_channels,
                f"{self.key}: slot index {slot!r} out of range (in_channels={self.in_channels})",
            )
            index = slot
        normalize = self.slot_spec(index).normalize
        require(
            normalize in WINDOW_NORMALIZES,
            f"{self.key}: slot {index} normalize={normalize!r} must be one of {WINDOW_NORMALIZES}",
        )
        center = normalize == "center_scale"
        return SlotWindowNorm(center=center, statistic="std" if center else "rms")

    def augmentation_allowed(self, name: str, *, slot: int | None = None) -> bool:
        if name not in self.allowed_augmentations:
            return False
        if slot is not None and self.in_channels > 1:
            return name not in self.slots[slot].forbid_augmentations
        return True

    # --- Validation ---------------------------------------------------------------

    def validate(self) -> None:
        where = self.key
        require(bool(self.species) and bool(self.modality), "Entry requires both species and modality")
        require_enum(self.layout, LAYOUTS, field="layout", where=where)
        require_enum(self.representation, REPRESENTATIONS, field="representation", where=where)
        require_enum(self.shortcut_downsample, SHORTCUTS, field="shortcut_downsample", where=where)
        require_enum(self.decoder_head, DECODER_HEADS, field="decoder_head", where=where)
        require_enum(self.channel_order_train, _ORDER_MODES, field="channel_order_train", where=where)
        require_enum(self.channel_order_eval, _ORDER_MODES, field="channel_order_eval", where=where)
        require_enum(self.resample, RESAMPLES, field="resample", where=where)
        require_enum(self.normalize, NORMALIZES, field="normalize", where=where)
        require_enum(self.loss, LOSSES, field="loss", where=where)
        require_enum(self.activation, ACTIVATIONS, field="activation", where=where)
        _check_operator_combo(
            resample=self.resample,
            normalize=self.normalize,
            loss=self.loss,
            activation=self.activation,
            where=where,
        )

        ndim = 2 if self.layout == "grid_2d" else 4
        require(len(self.canvas) == ndim, f"{where}: layout={self.layout} requires a {ndim}-D canvas, got {self.canvas}")
        require(len(self.patch) == ndim, f"{where}: expected a {ndim}-D patch, got {self.patch}")
        require(all(v > 0 for v in self.canvas), f"{where}: nonpositive canvas dimensions in {self.canvas}")
        require(all(v > 0 for v in self.patch), f"{where}: nonpositive patch dimensions in {self.patch}")
        bad = [(c, p) for c, p in zip(self.canvas, self.patch, strict=True) if c % p]
        require(not bad, f"{where}: canvas {self.canvas} is not divisible by patch {self.patch} ({bad})")

        # Stem and stage strides must multiply to the patch size so the model and loader use the same token grid.
        require(
            len(self.encoder_stem_stride) == ndim,
            f"{where}: expected {ndim} encoder_stem_stride values, got {self.encoder_stem_stride}",
        )
        total = list(self.encoder_stem_stride)
        for stage in self.encoder_stage_strides:
            require(len(stage) == ndim, f"{where}: wrong number of dimensions in encoder_stage_strides entry {stage}")
            total = [t * s for t, s in zip(total, stage, strict=True)]
        require(
            tuple(total) == tuple(self.patch),
            f"{where}: stem {self.encoder_stem_stride} × stages {self.encoder_stage_strides} = {tuple(total)}, "
            f"expected patch {self.patch}",
        )

        # Augmentations
        unknown = sorted(set(self.allowed_augmentations) - set(AUGMENTATIONS))
        require(not unknown, f"{where}: unknown allowed_augmentations {unknown}")
        if self.layout == "volume_4d":
            bad_aug = sorted(set(self.allowed_augmentations) & CHANNEL_AUGMENTATIONS)
            require(not bad_aug, f"{where}: volume_4d forbids channel augmentations {bad_aug}")
        if self.loss == "poisson":
            bad_aug = sorted(set(self.allowed_augmentations) & AMPLITUDE_AUGMENTATIONS)
            require(not bad_aug, f"{where}: Poisson entries forbid {bad_aug} because amplitude changes invalidate counts")
        if "type_drop" in self.allowed_augmentations:
            require(self.in_channels > 1, f"{where}: type_drop requires multiple slots")

        # Sampling rates
        require(
            all(r > 0 for r in self.rate_candidates),
            f"{where}: rate_candidates contains nonpositive rates {self.rate_candidates}",
        )
        require(
            tuple(sorted(self.rate_candidates)) == tuple(self.rate_candidates),
            f"{where}: rate_candidates must be sorted in ascending order, got {self.rate_candidates}",
        )
        missing = sorted(set(self.mllm_rates) - set(self.rate_candidates))
        require(not missing, f"{where}: mllm_rates contains values outside rate_candidates {missing}")
        if self.layout == "grid_2d" and self.resample != "none":
            require(bool(self.rate_candidates), f"{where}: resampling a grid_2d entry requires rate_candidates")
            require(len(self.supported_rate_hz) == 2 and
                    all(math.isfinite(v) for v in self.supported_rate_hz) and
                    0 < self.supported_rate_hz[0] <= self.supported_rate_hz[1],
                    f"{where}: explicit supported_rate_hz=[lower,upper] required")
            require(all(self.supported_rate_hz[0] <= v <= self.supported_rate_hz[1]
                        for v in self.rate_candidates), f"{where}: candidate outside supported rate range")
        else:
            require(not self.supported_rate_hz, f"{where}: native-only axis cannot declare resampling bounds")

        # Multiple slots
        require(self.in_channels >= 1, f"{where}: in_channels must be at least 1")
        if self.in_channels == 1:
            require(not self.slots, f"{where}: omit slots for in_channels=1")
        else:
            require(
                len(self.slots) == self.in_channels,
                f"{where}: slot count {len(self.slots)} differs from in_channels {self.in_channels}",
            )
            names = [s.name for s in self.slots]
            require(len(set(names)) == len(names), f"{where}: duplicate slot names in {names}")
            seen: dict[str, list[str]] = {}
            for slot in self.slots:
                slot.validate(where=f"{where}[{slot.name}]")
                if not slot.sensor_groups:
                    # Derived channels such as static fMRI mean and log sigma maps have no
                    # direct sensor_group. Only representation=static supports these slots.
                    require(
                        self.representation == "static",
                        f"{where}[{slot.name}]: a slot without sensor_groups requires representation=static",
                    )
                    continue
                for group in slot.sensor_groups:
                    seen.setdefault(group, []).append(slot.name)
            # One sensor_group can supply several slots. human/meg sends grad_planar to slots 1 and 2.
            # The manufacturer's within-position channel number determines the slot.
            # Each Elekta position_id has one magnetometer and two gradiometers with suffixes 2 and 3.
            # Resolve these channels using position and name.
            # The registry checks only that a slot accepts the group.
            for group, slot_names in seen.items():
                require(
                    len(slot_names) == 1 or len(set(slot_names)) == len(slot_names),
                    f"{where}: sensor_group={group!r} maps repeatedly to the same slot {slot_names}",
                )

        # accepts_groups
        require(bool(self.accepts_groups), f"{where}: accepts_groups is required")
        for group, unit in self.accepts_groups.items():
            require_enum(unit, UNIT_CLASSES, field=f"accepts_groups[{group}]", where=where)
        if self.in_channels > 1:
            declared = {g for s in self.slots for g in s.sensor_groups}
            if self.representation == "static":
                # Static slots hold derived maps. accepts_groups identifies the original bold group.
                require(
                    declared <= set(self.accepts_groups),
                    f"{where}: slot sensor_groups {sorted(declared)} extend beyond accepts_groups "
                    f"{sorted(self.accepts_groups)}",
                )
            else:
                require(
                    declared == set(self.accepts_groups),
                    f"{where}: slot sensor_groups {sorted(declared)} disagree with accepts_groups "
                    f"{sorted(self.accepts_groups)}",
                )

        # Dual fMRI representations
        if self.representation == "static":
            require(self.layout == "volume_4d", f"{where}: representation=static requires volume_4d")
            require(self.canvas[0] == 1, f"{where}: static data requires one frame, got {self.canvas[0]}")
            require(self.resample == "none", f"{where}: static data requires resample=none, got {self.resample}")
        if self.normalize == "voxel":
            require(
                self.representation == "dynamic",
                f"{where}: normalize=voxel requires dynamic representation, got {self.representation}",
            )
        if self.layout == "volume_4d":
            require(
                self.representation in ("static", "dynamic"),
                f"{where}: volume_4d entries must declare representation",
            )

        # Per-window normalization
        self._validate_window_norm(where)

        # Token budget and positional capacity
        require(self.max_tokens > 0, f"{where}: max_tokens must be positive")
        require(
            self.max_tokens <= self.canvas_tokens,
            f"{where}: max_tokens {self.max_tokens} exceeds canvas capacity {self.canvas_tokens}",
        )
        require(self.min_window_s > 0, f"{where}: min_window_s must be positive")
        if self.position_capacity:
            require(
                len(self.position_capacity) == len(self.token_grid),
                f"{where}: expected {len(self.token_grid)} position_capacity values, got {self.position_capacity}",
            )
            short = [
                (cap, grid)
                for cap, grid in zip(self.position_capacity, self.token_grid, strict=True)
                if cap < grid
            ]
            require(not short, f"{where}: position_capacity is smaller than the token grid ({short}). Out-of-range positions raise errors")
        if self.rope_base:
            require(
                len(self.rope_base) in ((1, 2, 4) if self.layout == "volume_4d" else
                                      (1,) if self.key == "behavior/continuous" else (1, 2))
                and all(math.isfinite(v) and v > 0 for v in self.rope_base),
                f"{where}: expected 1 or {len(self.token_grid)} rope_base values, got {self.rope_base}",
            )


    def _validate_window_norm(self, where: str) -> None:
        """Validate window_norm against the configured operators.

        * Each entry must specify a policy.
        * center_scale and scale_only require window_norm_v1.
          voxel, global_brain and none require policy none. A single entry cannot mix policies.
        * Poisson loss requires nonnegative targets, so its slots must skip centering.
        * Only behavior/continuous allows per_variable_override. Check its entry-level defaults here.
          The vocabulary sets each variable's own normalization.
        """
        spec = self.window_norm
        require(spec is not None, f"{where}: each YAML entry requires an explicit window_norm")
        require(isinstance(spec, WindowNormSpec), f"{where}: window_norm must be a WindowNormSpec, got {type(spec).__name__}")
        spec.validate(where=where)
        slots = [self.slot_spec(i) for i in range(self.in_channels)]
        windowed = [s.normalize in WINDOW_NORMALIZES for s in slots]
        if spec.policy == "none":
            require(
                not any(windowed),
                f"{where}: normalize values {sorted({s.normalize for s in slots})} require window_norm.policy=window_norm_v1, "
                f"got none",
            )
            return
        require(
            all(windowed) and self.normalize in WINDOW_NORMALIZES,
            f"{where}: window_norm.policy={spec.policy} requires normalize in {WINDOW_NORMALIZES}. "
            f"voxel, global_brain and none require policy=none (entry {self.normalize}, "
            f"slots {[s.normalize for s in slots]})",
        )
        for index, slot in enumerate(slots):
            if slot.loss == "poisson":
                require(
                    slot.normalize != "center_scale",
                    f"{where}: slot {index} ({slot.name}) cannot center targets (normalize=center_scale) with loss=poisson. "
                    f"Poisson loss requires nonnegative targets",
                )
        require(
            spec.per_variable_override == (self.key == "behavior/continuous"),
            f"{where}: window_norm.per_variable_override must be true only for behavior/continuous"
            f" (data/behavior/vocabulary.yaml controls centering per variable), got {spec.per_variable_override}",
        )


class ModalityRegistry:
    """Map species/modality to entries. Reject invalid combinations while loading."""

    contract = CONTRACT

    def __init__(self, entries: Mapping[str, ModalityEntry]) -> None:
        self._entries = dict(entries)
        for entry in self._entries.values():
            entry.validate()
        self._check_stem_groups()

    #: Fields that must match within a stem_group.
    #:
    #: Weight sharing requires agreement on three groups of settings.
    #:   * Stem shape depends on layout / canvas / patch / encoder_stem_stride /
    #:     encoder_stage_strides / in_channels / slots / representation /
    #:     shortcut_downsample. Any mismatch changes the convolution kernel shape.
    #:   * The head's output semantics depend on loss / activation / decoder_head / detail_refiner.
    #:     These determine what decoded values represent.
    #:   * The input distribution depends on resample / normalize / window_norm.
    #:     position_capacity and rope_base set the positional geometry and per-axis bases.
    _STEM_GROUP_SHARED = (
        "layout", "canvas", "patch", "encoder_stem_stride", "encoder_stage_strides",
        "in_channels", "slots", "representation", "shortcut_downsample",
        "loss", "activation", "decoder_head", "detail_refiner",
        "resample", "normalize", "position_capacity", "rope_base",
        # Along with normalize, window_norm controls the input distribution for a shared stem.
        "window_norm",
    )

    #: Fields that can differ in a stem group.
    _STEM_GROUP_FREE = (
        # Entries retain individual asset identities when sharing weights.
        "species", "modality", "stem_group", "accepts_groups", "notes",
        # Each entry can use the same weights at several sampling rates. Allowed rates do not determine
        # weights. A separate check ensures mllm_rates is a subset of rate_candidates.
        "rate_candidates", "mllm_rates", "supported_rate_hz",
        # max_tokens and min_window_s control window length without affecting kernel shapes.
        "max_tokens", "min_window_s",
        # Augmentations perturb the training inputs.
        "allowed_augmentations",
        # The stem is equivariant to row permutations (channel_order_train=random).
        "channel_order_train", "channel_order_eval",
        # The maximum number of row blocks at inference is independent of weights.
        "auto_chunk_max_chunks",
        # Reserved for the source metadata. The tokenizer ignores this field.
        "alignment_unit",
    )

    def _check_stem_groups(self) -> None:
        """Entries in each stem_group must match on every _STEM_GROUP_SHARED field.

        The stem shape depends on layout, canvas, patch, encoder_stem_stride,
        encoder_stage_strides, in_channels and slots. The head's output semantics depend on
        loss, activation, decoder_head and detail_refiner. Any mismatch makes sharing invalid.
        Reject conflicts even when some fields agree. In particular, choosing the first entry's
        canvas would silently hide an invalid group.

        To catch new dependencies, the two lists must form a complete partition
        of ModalityEntry fields. Every new field must belong to exactly one list.
        """
        names = {f.name for f in fields(ModalityEntry)}
        shared, free = set(self._STEM_GROUP_SHARED), set(self._STEM_GROUP_FREE)
        require(
            not (shared & free),
            f"_STEM_GROUP_SHARED and _STEM_GROUP_FREE overlap: {sorted(shared & free)}",
        )
        unclassified = names - shared - free
        require(
            not unclassified,
            f"Assign new ModalityEntry fields {sorted(unclassified)} to "
            f"_STEM_GROUP_SHARED for weight dependencies or explain why they belong to _STEM_GROUP_FREE",
        )
        require(
            not (shared | free) - names,
            f"Unknown fields in ModalityEntry lists: {sorted((shared | free) - names)}",
        )

        groups: dict[str, list[ModalityEntry]] = {}
        for entry in self._entries.values():
            if entry.stem_group:
                groups.setdefault(entry.stem_key, []).append(entry)
        for stem_key, members in groups.items():
            head = members[0]
            for other in members[1:]:
                diff = [
                    name
                    for name in self._STEM_GROUP_SHARED
                    if getattr(head, name) != getattr(other, name)
                ]
                require(
                    not diff,
                    f"stem_group {stem_key!r}: {head.key} and {other.key} differ in {diff}. "
                    f"Align those fields or assign separate stem groups before sharing stem and head weights.",
                )

    @classmethod
    def from_entries(cls, entries: Any) -> "ModalityRegistry":
        table: dict[str, ModalityEntry] = {}
        for entry in entries:
            require(entry.key not in table, f"Duplicate registry entry: {entry.key}")
            table[entry.key] = entry
        return cls(table)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[ModalityEntry]:
        return iter(self._entries.values())

    def __getitem__(self, key: str) -> ModalityEntry:
        try:
            return self._entries[key]
        except KeyError:
            raise ContractError(
                f"No registry entry for {key!r} (registered {sorted(self._entries)})"
            ) from None

    def get(self, species: str, modality: str) -> ModalityEntry:
        return self[f"{species}/{modality}"]

    def species(self) -> tuple[str, ...]:
        return tuple(sorted({e.species for e in self._entries.values()}))

    def of_species(self, species: str) -> tuple[ModalityEntry, ...]:
        return tuple(e for e in self._entries.values() if e.species == species)

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))
