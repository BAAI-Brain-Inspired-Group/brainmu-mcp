"""Bounded-memory I/O for the existing NumPy input and NeuralBundle formats."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np

_BUFFER = 1 << 20
_MAP_THRESHOLD = 32 << 20


class _Arrays(Mapping[str, np.ndarray]):
    """Read a member once even when validation and encoding both need it."""

    def __init__(self, source, scratch: Path):
        self.source = source
        self.files = source.files
        self.scratch = scratch
        self.cache: dict[str, np.ndarray] = {}

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __contains__(self, key):
        return key in self.files

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self.cache:
            member = self.source.zip.getinfo(key + ".npy")
            if member.file_size < _MAP_THRESHOLD:
                value = self.source[key]
            else:
                # mmap_mode on an NPZ does not map its members. Streaming the
                # member also verifies the ZIP CRC, for compressed and stored ZIPs.
                path = self.scratch / f"{len(self.cache)}.npy"
                with self.source.zip.open(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, _BUFFER)
                value = np.load(path, mmap_mode="r", allow_pickle=False)
            self.cache[key] = value
        return self.cache[key]


@contextmanager
def open_npz(path: Path) -> Iterator[_Arrays]:
    # Require an archive without loading a standalone .npy or probing for pickles.
    try:
        src = np.lib.npyio.NpzFile(path, allow_pickle=False)
    except zipfile.BadZipFile as exc:
        raise ValueError("Expected a valid .npz archive of named arrays. Check the file or recreate it with np.savez.") from exc
    with src, tempfile.TemporaryDirectory(prefix="brainmu-read-") as tmp:
        arrays = _Arrays(src, Path(tmp))
        try:
            yield arrays
        finally:
            arrays.cache.clear()


def _header(f, arr: np.ndarray, count: int) -> None:
    # NumPy reserves growth space for the first dimension in a C-order header.
    np.lib.format.write_array_header_1_0(
        f, {"descr": arr.dtype.str, "fortran_order": False, "shape": (count, *arr.shape[1:])}
    )


class _Rows:
    """Append contiguous rows and fill in the final length before publication."""

    def __init__(self, file, first: np.ndarray):
        self.file = file
        self.prototype = np.empty((0, *first.shape[1:]), dtype=first.dtype)
        self.count = 0
        _header(file, first, 0)
        self.start = file.tell()

    def append(self, values: np.ndarray) -> None:
        if values.dtype != self.prototype.dtype or values.shape[1:] != self.prototype.shape[1:]:
            raise ValueError("Inconsistent dtype or row shape across NeuralBundle batches.")
        self.file.write(memoryview(np.ascontiguousarray(values)).cast("B"))
        self.count += len(values)

    def finish(self) -> None:
        self.file.seek(0)
        _header(self.file, self.prototype, self.count)
        if self.file.tell() != self.start:
            raise ValueError("NumPy header length changed while writing NeuralBundle.")
        self.file.seek(0)


class BundleWriter:
    """Append arrays in order. Publish manifest.json only after all files close."""

    def __init__(self, directory: Path, stack: ExitStack):
        self.directory = directory
        self.stack = stack
        self.created: list[Path] = []
        self.rows: dict[str, _Rows] = {}
        self.mask_stream = None

    def _create(self, name: str):
        path = self.directory / name
        f = self.stack.enter_context(path.open("xb"))
        self.created.append(path)
        return f

    @classmethod
    @contextmanager
    def create(cls, directory: Path) -> Iterator[BundleWriter]:
        directory.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            writer = cls(directory, stack)
            try:
                # Competing encoders must claim this same first file.
                writer.archive = writer._create("tokens_and_side.npz")
                writer.zip = stack.enter_context(
                    zipfile.ZipFile(writer.archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1)
                )
                yield writer
                if not writer.archive.closed:
                    raise RuntimeError("NeuralBundle was not finalized.")
            except BaseException:
                try:
                    stack.close()
                finally:
                    for path in reversed(writer.created):
                        path.unlink(missing_ok=True)
                raise

    def save_npz(self, name: str, **arrays: np.ndarray) -> None:
        with self._create(name) as out:
            np.savez(out, **arrays)

    def append_masks(self, masks: np.ndarray, n_windows: int) -> None:
        """Compress padded observation masks directly without a run-sized scratch file."""
        if self.mask_stream is None:
            self.mask_stream = self.stack.enter_context(self.zip.open("obs_masks.npy", "w", force_zip64=True))
            _header(self.mask_stream, masks, n_windows)
        self.mask_stream.write(memoryview(np.ascontiguousarray(masks)).cast("B"))

    def append(self, name: str, values: np.ndarray) -> None:
        """Standalone NPYs go directly to disk. NPZ members are spooled separately."""
        if name not in self.rows:
            if name.endswith(".npy"):
                file = self._create(name)
            else:
                file = self.stack.enter_context(tempfile.SpooledTemporaryFile(max_size=_BUFFER))
            self.rows[name] = _Rows(file, values)
        self.rows[name].append(values)

    def finish(self, metadata: dict[str, np.ndarray], manifest: dict[str, Any], started: float) -> None:
        if self.mask_stream is not None:
            self.mask_stream.close()
        for name, rows in self.rows.items():
            rows.finish()
            if not name.endswith(".npy"):
                with self.zip.open(name + ".npy", "w", force_zip64=True) as dst:
                    shutil.copyfileobj(rows.file, dst, _BUFFER)
            rows.file.close()
        for name, arr in metadata.items():
            with self.zip.open(name + ".npy", "w", force_zip64=True) as dst:
                np.lib.format.write_array(dst, arr, allow_pickle=False)
        self.zip.close()
        self.archive.close()
        manifest["files"] = ["manifest.json", *(path.name for path in self.created)]
        manifest["encode_seconds"] = round(time.time() - started, 2)
        with self._create("manifest.json") as f:
            f.write((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
