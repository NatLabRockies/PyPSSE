import pytest

from pypsse import psse_config


def test_configured_path_matches_running_python(monkeypatch, tmp_path):
    psse_path = tmp_path / "PSSPY311"
    psse_path.mkdir()
    dll_path = tmp_path / "PSSBIN"
    dll_path.mkdir()
    config_path = tmp_path / "psse_paths.toml"
    config_path.write_text(
        f'[python]\n"3.11" = "{psse_path.as_posix()}"\n',
        encoding="utf-8",
    )
    dll_directories = []
    monkeypatch.setattr(psse_config, "PSSE_PATHS_CONFIG", config_path)
    monkeypatch.setattr(psse_config, "_running_python_version", lambda: "3.11")
    monkeypatch.setattr(psse_config.sys, "path", [])
    monkeypatch.setattr(psse_config, "_DLL_DIRECTORY_HANDLES", {})
    monkeypatch.setattr(
        psse_config.os,
        "add_dll_directory",
        lambda path: dll_directories.append(path),
    )

    configured_path = psse_config.configure_psse_path()

    assert configured_path == psse_path.resolve()
    assert str(configured_path) == psse_config.sys.path[0]
    assert dll_directories == [str(dll_path.resolve())]


def test_selected_path_must_match_running_python(monkeypatch, tmp_path):
    monkeypatch.setattr(psse_config, "_running_python_version", lambda: "3.11")

    with pytest.raises(RuntimeError, match="requires PSSPY311"):
        psse_config.configure_psse_path(tmp_path / "PSSPY39")


def test_selected_path_must_exist(monkeypatch, tmp_path):
    monkeypatch.setattr(psse_config, "_running_python_version", lambda: "3.11")

    with pytest.raises(FileNotFoundError, match="PSS/E Python API directory"):
        psse_config.configure_psse_path(tmp_path / "PSSPY311")


def test_missing_python_version_mapping_is_reported(monkeypatch, tmp_path):
    config_path = tmp_path / "psse_paths.toml"
    config_path.write_text('[python]\n"3.9" = "C:/PSSE/PSSPY39"\n', encoding="utf-8")
    monkeypatch.setattr(psse_config, "PSSE_PATHS_CONFIG", config_path)
    monkeypatch.setattr(psse_config, "_running_python_version", lambda: "3.12")

    with pytest.raises(RuntimeError, match="Python 3.12"):
        psse_config.configure_psse_path()


def test_simulation_settings_accept_selected_path(tmp_path):
    from pypsse.models import SimSettings

    psse_path = tmp_path / "PSSPY311"
    settings = SimSettings.model_validate(
        {
            "use_profile_manager": False,
            "simulation_mode": "Steady-state",
            "psse_path": str(psse_path),
        }
    )

    assert settings.psse_path == psse_path
