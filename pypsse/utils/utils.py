from pathlib import Path
from typing import Optional, get_args

import toml
from pydantic import BaseModel

from pypsse.common import EXPORTS_SETTINGS_FILENAME, SIMULATION_SETTINGS_FILENAME
from pypsse.models import ExportFileOptions, SimulationSettings


def load_settings(file_path: Path, example_path=None) -> SimulationSettings:
    """utility function to load the simulation file

    Args:
        file_path (Path): simulation file path
        example_path (_type_, optional): project path. Defaults to None.

    Returns:
        SimulationSettings: simulation settings
    """
    settings = toml.load(file_path)
    if example_path:
        settings["simulation"]["project_path"] = example_path
    settings = SimulationSettings(**settings)
    return settings


def _apply_settings(data: dict, overrides: dict, schema: type[BaseModel]) -> None:
    for key, value in overrides.items():
        if key not in schema.model_fields:
            msg = f"Unknown {schema.__name__} setting: {key}"
            raise ValueError(msg)
        field = schema.model_fields[key].annotation
        nested = next((t for t in (field, *get_args(field)) if isinstance(t, type) and issubclass(t, BaseModel)), None)
        if nested and isinstance(value, dict):
            _apply_settings(data.setdefault(key, {}), value, nested)
        else:
            data[key] = value


def load_project_settings(
    project_path: Path, *, simulation_overrides: Optional[dict] = None, export_overrides: Optional[dict] = None
) -> tuple[SimulationSettings, ExportFileOptions]:
    """Apply in-memory overrides before validation. Lists replace rather than extend."""

    sim_file = Path(project_path) / SIMULATION_SETTINGS_FILENAME
    ext_file = Path(project_path) / EXPORTS_SETTINGS_FILENAME
    settings = toml.load(sim_file)
    settings["simulation"]["project_path"] = project_path
    exports = toml.load(ext_file)
    _apply_settings(settings, simulation_overrides or {}, SimulationSettings)
    _apply_settings(exports, export_overrides or {}, ExportFileOptions)
    return SimulationSettings(**settings), ExportFileOptions(**exports)


def save_project_settings(
    destination: Path,
    settings: SimulationSettings,
    exports: ExportFileOptions,
    *,
    simulation_file: str = SIMULATION_SETTINGS_FILENAME,
    export_file: str = EXPORTS_SETTINGS_FILENAME,
) -> None:
    """Save effective settings without overwriting existing project files."""
    destination.mkdir(parents=True, exist_ok=True)
    for filename, model in ((simulation_file, settings), (export_file, exports)):
        with (destination / filename).open("x", encoding="utf-8") as stream:
            toml.dump(model.model_dump(mode="json", exclude_none=True), stream)
