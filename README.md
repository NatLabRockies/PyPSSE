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
test dependencies and optional features with uv:

```sh
uv sync --managed-python --group test --extra server --extra mdao
uv run --managed-python --group test --extra server --extra mdao pytest tests -n 20
```

### Contact Information
- [Aadil Latif](mailto:aadil.latif@nrel.gov)
- [Kapil Duwadi](mailto:kapil.duwadi@nrel.gov)

###

For usage guidance, please see [PyPSSE documentation](https://natlabrockies.github.io/PyPSSE/)


