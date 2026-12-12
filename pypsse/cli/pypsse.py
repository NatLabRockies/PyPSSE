"""Main CLI command for PyDSS."""

import click
from importlib.util import find_spec
from loguru import logger

from pypsse.cli.create_profiles import create_profiles
from pypsse.cli.create_project import create_project
from pypsse.cli.explore import explore
from pypsse.cli.run import run
from pypsse.cli.profiles import get_profiles

server_dependencies_installed = find_spec("fastmcp") is not None
if server_dependencies_installed:
    from pypsse.cli.serve import serve
else:
    logger.warning(
        "MCP server requires Python 3.10 or newer and 'pip install NREL-pypsse[server]'"
    )


@click.group()
def cli():
    """PyPSSE commands"""


cli.add_command(create_project)
cli.add_command(run)
cli.add_command(create_profiles)
cli.add_command(explore)
cli.add_command(get_profiles)
if server_dependencies_installed:
    cli.add_command(serve)
