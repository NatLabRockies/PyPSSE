from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from pypsse.models import MdaoInput
from pypsse.modes.pcm import ProductionCostModel
from pypsse.simulator import Simulator
from pypsse.utils.utils import load_project_settings, save_project_settings


def test_pcm_runtime(example_project, tmp_path: Path):
    project = example_project("static_example")
    original = {p: p.read_bytes() for p in project.glob("*.toml")}
    run = tmp_path / "run"
    settings, exports = load_project_settings(
        project,
        simulation_overrides={
            "simulation": {"simulation_mode": "PCM", "case_study": None},
            "bus_subsystems": {"bus_subsystem_list": [[153, 3011]]},
        },
        export_overrides={"buses": ["PU"], "machines": ["P", "Q"]},
    )
    assert settings.simulation.case_study is None
    assert settings.bus_subsystems.publish_subsystems == [0]
    save_project_settings(run, settings, exports)
    restored, selections = load_project_settings(run)
    assert restored.simulation.raw_file == settings.simulation.raw_file
    assert selections == exports
    assert {p: p.read_bytes() for p in original} == original
    sim = Simulator(settings, exports)
    try:
        values = []
        for mw in (200, 210, 200):
            sim.sim.reload()
            sim.sim.apply_input(MdaoInput(asset_type="Load", asset_bus=153, asset_id="1", attributes={"realar1": mw}))
            sim.sim.step(0)
            result = sim.sim.read_period([153], [(3011, "1")])
            assert result["voltage"][0] == pytest.approx(sim.psse.busdat(153, "PU")[1])
            assert result["slack_mw"] == pytest.approx(sim.psse.macdat(3011, "1", "P")[1])
            assert result["slack_mvar"] == pytest.approx(sim.psse.macdat(3011, "1", "Q")[1])
            values.append(result["slack_mw"])
        assert values[0] != pytest.approx(values[1])
        assert values[0] == pytest.approx(values[2])
    finally:
        sim.force_psse_halt()


def test_unknown_override(example_project):
    with pytest.raises(ValueError, match="unknown_field"):
        load_project_settings(
            example_project("static_example"), simulation_overrides={"simulation": {"unknown_field": 1}}
        )


def test_pcm_unsolved_does_not_advance():
    pcm = object.__new__(ProductionCostModel)
    pcm.psse = Mock()
    pcm.psse.fnsl.return_value = 0
    pcm.psse.solved.return_value = 2
    pcm.settings = pcm.raw_data = None
    pcm.time = 0
    with patch("pypsse.modes.pcm.DC2ACconverter") as converter, pytest.raises(RuntimeError, match="code 2"):
        pcm.step(0)
    converter.return_value.if_solved.assert_called_once_with(1, 5)
    assert pcm.time == 0
