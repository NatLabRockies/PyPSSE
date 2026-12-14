[![PyPI Downloads](https://static.pepy.tech/personalized-badge/nrel-pypsse?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/nrel-pypsse)
 
 ## Welcome to the PyPSSE Repository

A python wrapper around psspy (python API for PSSE simulator) to perform
- Time series power flow and dynamic simulation for power system fault
- Time series profile management
- Co-simulation using HELICS
- Co-optimization / co-design using OpenMDAO
- PyPSSE server implementation

## Running tests

Tests that instantiate `Simulator` require PSSE. The optional
`aggregatedderapp` module is only required when transmission IBRs are configured.
The repository pins its uv environment to Python 3.9 to match the PSSE 35.4
configuration. From the package root, create the environment and install the
test dependencies and the OpenMDAO feature with uv:

```sh
uv sync --managed-python --group test --extra mdao
uv run --managed-python --group test --extra mdao pytest tests -n 20
```

The FastMCP server requires Python 3.10 or newer. To test it with the Python
3.11 PSS/E installation instead:

```sh
uv sync --python 3.11 --group test --extra server --extra mdao
uv run --python 3.11 --group test --extra server --extra mdao pytest tests -n 20
```

Omit `-n 20` to run the same suite serially.

### PCM runtime settings

`load_project_settings(project, simulation_overrides=..., export_overrides=...)`
in `pypsse.utils.utils` merges nested settings in memory before validation;
lists replace the original list. For an allocated RAW case, set the `simulation`
section's `simulation_mode` to `"PCM"`, `case_study` to `None` and `raw_file`
to the absolute RAW path. Select `buses=["PU"]` and `machines=["P", "Q"]`
in the export overrides for voltage and slack injections. Use
`save_project_settings(new_directory, settings, exports)` to record both
effective TOMLs without overwriting existing files.

Construct `Simulator(settings, exports)` once. For independent periods use
`simulator.sim.reload()`, `apply_input(MdaoInput(...))` for each existing
load or machine, `step()` and `read_period(bus_numbers, slack_bus_id_pairs)`.
`realar1` is MW. A failed write or unsolved case raises; PCM retries the
fixed case without introducing extra generators. Call `force_psse_halt()`
in `finally`. This Python API requires neither OpenMDAO nor a PyPSSE server.

### MCP server

Install `NREL-pypsse[server]` using Python 3.10 or newer and run `pypsse serve`.
The server exposes streamable HTTP at `http://127.0.0.1:9090/mcp`; `--host-ip`
and `--port` select the bind address. It has no authentication, so do not expose
it to untrusted networks. MCP tools create a simulation from a project directory
on the server, list instances, check status, run or step a simulation, query
the latest step, and delete an instance. Each instance runs in its own process.
The former REST endpoints and WebSocket protocol are no longer available.
For project upload and artifact download, see [the MCP API guide](docs/code/api.md).

### Selecting a PSS/E Python API

PyPSSE selects the PSS/E Python API directory from
`pypsse/defaults/psse_paths.toml` using the running Python major and minor
version. The default configuration maps Python 3.9 to PSSE 35.4 (`PSSPY39`) and
Python 3.11 to PSSE 35.6 (`PSSPY311`). Update those paths for your installation.
To select a different installation for a project, set `psse_path` under
`[simulation]` in its settings TOML. PyPSSE checks that the selected folder
matches the running Python version and exists before importing PSS/E.

### Contact Information
- [Aadil Latif](mailto:aadil.latif@nrel.gov)
- [Kapil Duwadi](mailto:kapil.duwadi@nrel.gov)

###

For usage guidance, please see [PyPSSE documentation](https://natlabrockies.github.io/PyPSSE/)


