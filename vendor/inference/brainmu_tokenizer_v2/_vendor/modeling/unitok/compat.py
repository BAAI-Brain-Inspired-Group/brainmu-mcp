def normalize_axial_rope_scaling(value, *, name="rope_scaling"):
    if value is None or value == "none":
        return "none"
    raise ValueError(f"{name}: only ordinary axial RoPE is supported")
