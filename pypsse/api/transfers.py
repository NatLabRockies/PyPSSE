"""Bounded file transfers for MCP project uploads and artifact downloads."""

import base64
import binascii
import shutil
import tempfile
import threading
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

MAX_CHUNK_SIZE = 1024 * 1024


class ProjectUploads:
    def __init__(self):
        self._uploads = {}
        self._lock = threading.RLock()

    def begin(self, parent_directory: str, project_name: str) -> str:
        parent = Path(parent_directory).expanduser().resolve()
        if not parent.is_dir():
            raise FileNotFoundError(f"Project parent directory does not exist: {parent}")
        if (
            not project_name
            or project_name in {".", ".."}
            or "/" in project_name
            or "\\" in project_name
            or ":" in project_name
        ):
            raise ValueError("project_name must be a single directory name")
        destination = parent / project_name
        if destination.exists():
            raise FileExistsError(f"Project already exists: {destination}")
        with self._lock:
            if any(item[1] == destination for item in self._uploads.values()):
                raise ValueError(f"An upload is already in progress for {destination}")
            temporary = tempfile.TemporaryDirectory(prefix=".pypsse-upload-", dir=parent)
            upload_id = str(uuid4())
            self._uploads[upload_id] = (temporary, destination)
            return upload_id

    def append(self, upload_id: str, offset: int, data: str) -> int:
        if len(data) > ((MAX_CHUNK_SIZE + 2) // 3) * 4:
            raise ValueError(f"Chunk exceeds {MAX_CHUNK_SIZE} bytes")
        try:
            chunk = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Chunk must contain valid base64") from exc
        if not chunk or len(chunk) > MAX_CHUNK_SIZE:
            raise ValueError(f"Chunk must contain 1 to {MAX_CHUNK_SIZE} bytes")
        with self._lock:
            temporary, _ = self._get(upload_id)
            archive_path = Path(temporary.name) / "project.zip"
            current_offset = archive_path.stat().st_size if archive_path.exists() else 0
            if offset != current_offset:
                raise ValueError(f"Invalid upload offset {offset}; expected {current_offset}")
            with archive_path.open("ab") as archive:
                archive.write(chunk)
            return current_offset + len(chunk)

    def finish(self, upload_id: str) -> str:
        with self._lock:
            temporary, destination = self._get(upload_id)
            archive_path = Path(temporary.name) / "project.zip"
            if destination.exists():
                raise FileExistsError(f"Project already exists: {destination}")
            with tempfile.TemporaryDirectory(dir=temporary.name) as extraction:
                root = Path(extraction)
                with zipfile.ZipFile(archive_path) as archive:
                    for entry in archive.infolist():
                        name = entry.filename.replace("\\", "/")
                        parts = PurePosixPath(name).parts
                        windows_path = PureWindowsPath(name)
                        if (
                            not parts
                            or ".." in parts
                            or name.startswith("/")
                            or windows_path.drive
                            or any(":" in part for part in parts)
                            or (entry.external_attr >> 16) & 0o170000 == 0o120000
                        ):
                            raise ValueError(f"Unsafe archive entry: {entry.filename}")
                        path = root.joinpath(*parts)
                        if entry.is_dir():
                            path.mkdir(parents=True, exist_ok=True)
                        else:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            with archive.open(entry) as source, path.open("xb") as target:
                                shutil.copyfileobj(source, target, length=MAX_CHUNK_SIZE)
                root.rename(destination)
            del self._uploads[upload_id]
            temporary.cleanup()
            return str(destination)

    def cancel(self, upload_id: str) -> None:
        with self._lock:
            temporary, _ = self._get(upload_id)
            del self._uploads[upload_id]
            temporary.cleanup()

    def close(self) -> None:
        with self._lock:
            for upload_id in list(self._uploads):
                self.cancel(upload_id)

    def _get(self, upload_id: str):
        if upload_id not in self._uploads:
            raise ValueError(f"Unknown project upload: {upload_id}")
        return self._uploads[upload_id]


def read_artifact(project_path: Path, relative_path: str, offset: int, size: int) -> dict:
    if offset < 0 or not 1 <= size <= MAX_CHUNK_SIZE:
        raise ValueError(f"offset must be nonnegative and size must be 1 to {MAX_CHUNK_SIZE}")
    project = project_path.resolve()
    path = (project / relative_path).resolve()
    allowed = [(project / name).resolve() for name in ("exports", "logs")]
    if not path.is_relative_to(project) or not any(path.is_relative_to(root) for root in allowed):
        raise ValueError("Artifact must be within the project's exports or logs directory")
    with path.open("rb") as artifact:
        artifact.seek(0, 2)
        length = artifact.tell()
        if offset > length:
            raise ValueError(f"Artifact offset {offset} exceeds file size {length}")
        artifact.seek(offset)
        data = artifact.read(size)
    next_offset = offset + len(data)
    return {
        "data": base64.b64encode(data).decode("ascii"),
        "next_offset": next_offset,
        "eof": next_offset == length,
    }
