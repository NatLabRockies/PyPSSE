from uuid import uuid4

import h5py
from datetime import datetime

from pypsse.data_writers.hdf5 import HDF5Writer
from pypsse.utils.utils import load_project_settings
from pypsse.enumerations import ExportModes
from pypsse.simulator import Simulator


def test_hdf5_writer_closes_without_rows(tmp_path):
    writer = HDF5Writer(tmp_path, column_length=1)
    writer.close_store()
    assert not writer.store.id.valid


def test_hdf5_writer_handles_string_columns(tmp_path):
    writer = HDF5Writer(tmp_path, column_length=2, filename_prefix="strings")
    writer.write(datetime(2020, 1, 1), {"Buses_NAME": {"1": "Bus 1"}}, 1)
    writer.write(datetime(2020, 1, 2), {"Buses_NAME": {"1": "Bus 2"}}, 1)
    writer.close_store()

    with h5py.File(tmp_path / "strings_simulation_results.hdf5") as results:
        assert results["Buses_NAME"]["1"][:].tolist() == [b"Bus 1", b"Bus 2"]

def test_writer_csv(example_project):
    example_path = example_project("static_example")
    sim_settings, exp_settings = load_project_settings(example_path)
    sim_settings.helics.cosimulation_mode = False
    exp_settings.filename_prefix = str(uuid4())
    exp_settings.file_format = ExportModes.CSV
    sim = Simulator(sim_settings, exp_settings)
    sim.run()
    del sim


def test_writer_hdf5(example_project):
    example_path = example_project("static_example")
    sim_settings, exp_settings = load_project_settings(example_path)
    sim_settings.helics.cosimulation_mode = False
    exp_settings.filename_prefix = str(uuid4())
    exp_settings.file_format = ExportModes.H5
    sim = Simulator(sim_settings, exp_settings)
    sim.run()

def test_writer_json(example_project):
    example_path = example_project("static_example")
    sim_settings, exp_settings = load_project_settings(example_path)
    sim_settings.helics.cosimulation_mode = False
    exp_settings.filename_prefix = str(uuid4())
    exp_settings.file_format = ExportModes.JSON
    sim = Simulator(sim_settings, exp_settings)
    sim.run()
    # settings.export.
