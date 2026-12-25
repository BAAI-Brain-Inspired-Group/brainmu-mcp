"""Validate physical inputs before resampling or padding."""


class PreprocessError(ValueError):
    """An input cannot be represented by the requested tokenizer."""


def require(condition, message: str) -> None:
    if not condition:
        raise PreprocessError(message)
