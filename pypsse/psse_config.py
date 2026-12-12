import os
import sys
from pathlib import Path
from typing import Dict, Optional, Union

import toml

PSSE_PATHS_CONFIG = Path(__file__).parent / "defaults" / "psse_paths.toml"
_DLL_DIRECTORY_HANDLES: Dict[str, object] = {}


def _running_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def configure_psse_path(psse_path: Optional[Union[str, Path]] = None) -> Path:
    python_version = _running_python_version()
    expected_api_folder = f"PSSPY{python_version.replace('.', '')}"
    if psse_path is None:
        configured_paths = toml.load(PSSE_PATHS_CONFIG)["python"]
        if python_version not in configured_paths:
            raise RuntimeError(
                f"No PSS/E Python API path is configured for Python {python_version} "
                f"in {PSSE_PATHS_CONFIG}."
            )
        psse_path = configured_paths[python_version]

    psse_path = Path(psse_path).expanduser()
    if psse_path.name.upper() != expected_api_folder:
        raise RuntimeError(
            f"PSS/E API path {psse_path} is for {psse_path.name}, but the running "
            f"Python {python_version} requires {expected_api_folder}."
        )
    if not psse_path.is_dir():
        raise FileNotFoundError(f"PSS/E Python API directory does not exist: {psse_path}")

    dll_directory = psse_path.parent / "PSSBIN"
    if not dll_directory.is_dir():
        raise FileNotFoundError(f"PSS/E binary directory does not exist: {dll_directory}")

    resolved_path = str(psse_path.resolve())
    if resolved_path not in sys.path:
        sys.path.insert(0, resolved_path)

    resolved_dll_directory = str(dll_directory.resolve())
    if resolved_dll_directory not in _DLL_DIRECTORY_HANDLES:
        _DLL_DIRECTORY_HANDLES[resolved_dll_directory] = os.add_dll_directory(
            resolved_dll_directory
        )

    return Path(resolved_path)
