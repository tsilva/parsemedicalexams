"""Local receipt for a successfully completed incremental parser run."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows uses the ordinary parser path.
    fcntl = None


def _signature(metadata: os.stat_result) -> list[int]:
    return [
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
        metadata.st_mode,
    ]


def _key(path: Path) -> str:
    return hashlib.sha256(os.fsencode(path.absolute())).hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path: Path) -> str:
    """Hash a regular file and reject a change during the read."""
    with path.open("rb") as source:
        start = _signature(os.fstat(source.fileno()))
        hasher = hashlib.sha256()
        for chunk in iter(lambda: source.read(256 * 1024), b""):
            hasher.update(chunk)
    if _signature(path.stat()) != start:
        raise OSError("File changed while reading its fingerprint")
    return hasher.hexdigest()


def capture_inputs(paths, previous_inputs: dict | None = None) -> dict | None:
    """Read contents only for paths with no usable cached filesystem identity."""
    previous_inputs = previous_inputs or {}
    inputs = {}
    try:
        for path in sorted(set(paths)):
            metadata = path.stat()
            if not stat.S_ISREG(metadata.st_mode):
                return None
            signature = _signature(metadata)
            key = _key(path)
            previous = previous_inputs.get(key)
            if (
                isinstance(previous, list)
                and len(previous) == 2
                and previous[0] == signature
                and isinstance(previous[1], str)
                and len(previous[1]) == 64
            ):
                inputs[key] = previous
            else:
                digest = file_digest(path)
                if _signature(path.stat()) != signature:
                    return None
                inputs[key] = [signature, digest]
    except OSError:
        return None
    return inputs


def input_digest(inputs: dict | None) -> str | None:
    if inputs is None:
        return None
    return _digest({key: entry[1] for key, entry in inputs.items()})


def known_file_digest(inputs: dict | None, path: Path) -> str | None:
    if inputs is None:
        return None
    entry = inputs.get(_key(path))
    if isinstance(entry, list) and len(entry) == 2:
        return entry[1]
    return None


def artifact_stamp(paths) -> str | None:
    """Stat selected validation artifacts without reading their contents."""
    try:
        return _digest([(_key(path), _signature(path.stat())) for path in sorted(set(paths))])
    except OSError:
        return None


class RunCache:
    def __init__(self, output_path: Path, settings: object):
        self.path = output_path / ".parser-inputs.json"
        self.settings = _digest(settings)

    @contextmanager
    def locked(self):
        if fcntl is None:
            yield {}
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                try:
                    previous = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    previous = {}
                if not isinstance(previous, dict) or previous.get("version") != 1:
                    previous = {}
                if not isinstance(previous.get("inputs"), dict):
                    previous["inputs"] = {}
                yield previous
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def matches(self, previous: dict, inputs: dict | None, artifacts: str | None) -> bool:
        return (
            inputs is not None
            and artifacts is not None
            and previous.get("settings") == self.settings
            and previous.get("input_digest") == input_digest(inputs)
            and previous.get("artifacts") == artifacts
        )

    def invalidate(self) -> None:
        if fcntl is not None:
            self.path.unlink(missing_ok=True)

    def save(self, inputs: dict | None, artifacts: str | None) -> None:
        if fcntl is None or inputs is None or artifacts is None:
            return
        receipt = {
            "version": 1,
            "settings": self.settings,
            "inputs": inputs,
            "input_digest": input_digest(inputs),
            "artifacts": artifacts,
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent,
                prefix=".parser-inputs-",
                delete=False,
                mode="w",
                encoding="utf-8",
            ) as target:
                temporary = Path(target.name)
                json.dump(receipt, target, separators=(",", ":"))
            temporary.replace(self.path)
        except OSError:
            logging.getLogger(__name__).warning("Could not save incremental parser receipt")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
