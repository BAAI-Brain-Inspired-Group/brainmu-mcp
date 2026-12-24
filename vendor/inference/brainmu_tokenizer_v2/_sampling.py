"""Training sampling constants (the vendored ``configs/tokenizer_sampling.json`` of the training source)."""
import json
from pathlib import Path

SAMPLING = json.loads((Path(__file__).parent / "_vendor" / "configs" / "tokenizer_sampling.json").read_text())
