"""Stable tool outputs. Scientific reports retain their additional, analysis-specific fields."""
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import __version__


class Result(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: str


class RuntimeStatus(Result):
    server_version: str = __version__
    device: str
    routes: dict[str, Any]
    optional_tools: dict[str, dict[str, bool | str]] = Field(default_factory=dict)


class Weights(Result):
    route: str
    path: str
    reused: bool
    verified: bool
    size_bytes: int
    sha256: str


class Catalog(Result):
    datasets: list[dict[str, Any]]
    total: int


class Download(Result):
    output_dir: str
    dataset_id: str
    files: int
    size_bytes: int
    archives: list[dict[str, Any]]
    validation: str


class Archive(Result):
    dataset: str
    catalog_sessions: int
    local_sessions: int
    session_ids: list[str] | None = None
    local_session_ids: list[str] | None = None
    session_id: str | None = None
    sample_ids: list[str] | None = None
    tokens: dict[str, Any] | None = None


class Bundle(Result):
    bundle_dir: str
    entry: str
    n_windows: int
    total_tokens: int
    clock_source: str
    token_representations: list[str]


class Preprocessing(Result):
    outputs: dict[str, str]


class ArrayFile(Result):
    output_npz_path: str


class Alignment(ArrayFile):
    n_windows: int
    empty_windows: int
    clock: dict[str, Any]
    mode: str


class Selection(ArrayFile):
    n_tokens: int
    bundle_dir: str
    time_mode: str


class Comparison(Result):
    metric: str
    scores: list[dict[str, Any]]
    n_test: int
    cv: dict[str, Any]


class Relationships(Result):
    n_observations: int
    pairs: list[dict[str, Any]]
    scope: str


class VisualBundle(Result):
    visual_bundle_dir: str
    paired_npz_path: str | None = None


class Report(Result):
    report_path: str


class Probe(Report):
    n_windows: int
    cross_validation: dict[str, Any]
