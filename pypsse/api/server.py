"""MCP access to isolated PyPSSE simulation instances."""

import logging
import multiprocessing
import threading
from contextlib import asynccontextmanager
from enum import Enum
from multiprocessing.connection import wait
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastmcp import FastMCP

from pypsse.api.transfers import MAX_CHUNK_SIZE, ProjectUploads, read_artifact
from pypsse.common import SIMULATION_SETTINGS_FILENAME

logger = logging.getLogger(__name__)


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, Enum):
        return value.value
    return value


def _simulation_worker(connection, project_path):
    """Keep each PSS/E instance in its own process."""
    from pypsse.simulator import Simulator
    from pypsse.utils.utils import load_project_settings

    simulator = None
    halted = False
    try:
        settings, export_settings = load_project_settings(Path(project_path))
        simulator = Simulator(settings, export_settings)
        simulation_time = 0.0
        latest_results = None
        connection.send((True, None))
        while True:
            command = connection.recv()
            try:
                if command == "close":
                    if not halted:
                        simulator.force_psse_halt()
                        halted = True
                    connection.send((True, None))
                    break
                if command == "status":
                    result = {"status": _json_value(simulator._status)}
                elif command == "run":
                    simulator.run()
                    halted = True
                    result = {"status": _json_value(simulator._status)}
                elif command == "step":
                    if halted:
                        raise RuntimeError("The simulation has already finished")
                    latest_results = _json_value(simulator.step(simulation_time))
                    if simulator.inc_time:
                        simulation_time += simulator.settings.simulation.simulation_step_resolution.total_seconds()
                    result = latest_results
                elif command == "results":
                    if latest_results is None:
                        raise RuntimeError("Run a simulation step before querying results")
                    result = latest_results
                else:
                    raise ValueError(f"Unknown simulation command: {command}")
                connection.send((True, result))
            except Exception as exc:
                logger.exception("Simulation command %s failed", command)
                connection.send((False, f"{type(exc).__name__}: {exc}"))
    except Exception as exc:
        logger.exception("Simulation worker failed")
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


class SimulationManager:
    """Manage one isolated worker per simulation."""

    def __init__(self):
        self._context = multiprocessing.get_context("spawn")
        self._instances = {}
        self._lock = threading.RLock()

    @staticmethod
    def _receive(process, connection):
        wait([connection, process.sentinel])
        if not connection.poll():
            raise RuntimeError(f"Simulation worker exited with code {process.exitcode}")
        try:
            success, result = connection.recv()
        except EOFError as exc:
            raise RuntimeError("Simulation worker closed its connection unexpectedly") from exc
        if not success:
            raise RuntimeError(result)
        return result

    def create(self, project_path):
        path = Path(project_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Project directory does not exist: {path}")
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_simulation_worker, args=(child, str(path)))
        try:
            process.start()
            child.close()
            self._receive(process, parent)
        except Exception:
            parent.close()
            child.close()
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
            raise
        with self._lock:
            instance_id = str(uuid4())
            self._instances[instance_id] = (process, parent, threading.RLock(), path)
        return instance_id

    def call(self, instance_id, command):
        with self._lock:
            if instance_id not in self._instances:
                raise ValueError(f"Unknown simulation instance: {instance_id}")
            process, connection, instance_lock, _ = self._instances[instance_id]
        with instance_lock:
            if not process.is_alive():
                raise RuntimeError(f"Simulation worker exited with code {process.exitcode}")
            connection.send(command)
            return self._receive(process, connection)

    def delete(self, instance_id):
        with self._lock:
            if instance_id not in self._instances:
                raise ValueError(f"Unknown simulation instance: {instance_id}")
            process, connection, instance_lock, _ = self._instances.pop(instance_id)
        with instance_lock:
            try:
                if process.is_alive():
                    connection.send("close")
                    self._receive(process, connection)
            finally:
                connection.close()
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join()

    def list_instances(self):
        with self._lock:
            return list(self._instances)

    def project_path(self, instance_id):
        with self._lock:
            if instance_id not in self._instances:
                raise ValueError(f"Unknown simulation instance: {instance_id}")
            return self._instances[instance_id][3]

    def close(self):
        for instance_id in self.list_instances():
            try:
                self.delete(instance_id)
            except Exception:
                logger.exception("Failed to close simulation instance %s", instance_id)


class Server:
    def __init__(self, manager=None):
        self.manager = manager if manager is not None else SimulationManager()
        self.uploads = ProjectUploads()

        @asynccontextmanager
        async def lifespan(_server):
            try:
                yield
            finally:
                try:
                    self.manager.close()
                finally:
                    self.uploads.close()

        self.mcp = FastMCP("PyPSSE", lifespan=lifespan)
        self.mcp.tool()(self.create_instance)
        self.mcp.tool()(self.list_projects)
        self.mcp.tool()(self.list_instances)
        self.mcp.tool()(self.get_status)
        self.mcp.tool()(self.run_simulation)
        self.mcp.tool()(self.run_step)
        self.mcp.tool()(self.query_results)
        self.mcp.tool()(self.delete_instance)
        self.mcp.tool()(self.begin_project_upload)
        self.mcp.tool()(self.upload_project_chunk)
        self.mcp.tool()(self.finish_project_upload)
        self.mcp.tool()(self.cancel_project_upload)
        self.mcp.tool()(self.read_artifact_chunk)
        self.mcp.tool()(self.list_artifacts)

    def create_instance(self, project_path: str) -> str:
        """Create an isolated PSS/E instance from a project directory on the server."""
        return self.manager.create(project_path)

    def list_projects(self, parent_directory: str) -> list[str]:
        """List project directories in a server-side parent directory."""
        parent = Path(parent_directory).expanduser().resolve()
        if not parent.is_dir():
            raise FileNotFoundError(f"Project parent directory does not exist: {parent}")
        return sorted(
            str(path) for path in parent.iterdir()
            if path.is_dir() and (path / SIMULATION_SETTINGS_FILENAME).is_file()
        )

    def list_instances(self) -> list[str]:
        """List active simulation instance IDs."""
        return self.manager.list_instances()

    def get_status(self, instance_id: str) -> dict:
        """Get the current status of a simulation instance."""
        return self.manager.call(instance_id, "status")

    def run_simulation(self, instance_id: str) -> dict:
        """Run an instance to completion and export its results."""
        return self.manager.call(instance_id, "run")

    def run_step(self, instance_id: str) -> dict:
        """Run one time step and return its results."""
        return self.manager.call(instance_id, "step")

    def query_results(self, instance_id: str) -> dict:
        """Return the most recent step's results."""
        return self.manager.call(instance_id, "results")

    def delete_instance(self, instance_id: str) -> str:
        """Close a simulation instance and its worker."""
        self.manager.delete(instance_id)
        return f"Closed simulation instance {instance_id}"

    def begin_project_upload(self, parent_directory: str, project_name: str) -> str:
        """Begin uploading a ZIP project into a new server-side directory."""
        return self.uploads.begin(parent_directory, project_name)

    def upload_project_chunk(self, upload_id: str, offset: int, data: str) -> int:
        """Append a base64-encoded ZIP chunk and return the next byte offset."""
        return self.uploads.append(upload_id, offset, data)

    def finish_project_upload(self, upload_id: str) -> str:
        """Validate and extract an uploaded ZIP project; return its directory."""
        return self.uploads.finish(upload_id)

    def cancel_project_upload(self, upload_id: str) -> str:
        """Discard an unfinished project upload."""
        self.uploads.cancel(upload_id)
        return f"Cancelled project upload {upload_id}"

    def read_artifact_chunk(
        self, instance_id: str, relative_path: str, offset: int = 0, size: int = MAX_CHUNK_SIZE
    ) -> dict:
        """Read a base64-encoded chunk from an instance's exports or logs."""
        return read_artifact(self.manager.project_path(instance_id), relative_path, offset, size)

    def list_artifacts(self, instance_id: str) -> list[str]:
        """List files in an instance's exports and logs directories."""
        project = self.manager.project_path(instance_id).resolve()
        files = []
        for folder in ("exports", "logs"):
            directory = project / folder
            if directory.is_dir():
                files.extend(
                    str(path.relative_to(project))
                    for path in directory.rglob("*")
                    if path.is_file() and path.resolve().is_relative_to(project)
                )
        return sorted(files)


def run_server(host: str, port: int):
    """Serve the MCP endpoint over streamable HTTP."""
    Server().mcp.run(transport="http", host=host, port=port)
