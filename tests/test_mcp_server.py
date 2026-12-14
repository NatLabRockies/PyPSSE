import asyncio
import base64
import io
import zipfile
from pathlib import Path

import pytest

fastmcp = pytest.importorskip("fastmcp")

from pypsse.api.server import Server


def test_project_upload_and_artifact_download(tmp_path):
    class Manager:
        def project_path(self, instance_id):
            assert instance_id == "instance"
            return tmp_path / "project"

        def close(self):
            pass

    server = Server(manager=Manager())
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("simulation_settings.toml", "[simulation]")

    upload_id = server.begin_project_upload(str(tmp_path), "project")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    assert server.upload_project_chunk(upload_id, 0, encoded) == len(data.getvalue())
    with pytest.raises(ValueError, match="offset"):
        server.upload_project_chunk(upload_id, 0, encoded)
    project = server.finish_project_upload(upload_id)
    assert (tmp_path / "project" / "simulation_settings.toml").read_text() == "[simulation]"
    assert project == str(tmp_path / "project")

    artifacts = tmp_path / "project" / "exports"
    artifacts.mkdir()
    (artifacts / "results.h5").write_bytes(b"abcdef")
    assert server.list_projects(str(tmp_path)) == [str(tmp_path / "project")]
    assert server.list_artifacts("instance") == [str(Path("exports") / "results.h5")]
    chunk = server.read_artifact_chunk("instance", "exports/results.h5", 2, 3)
    assert base64.b64decode(chunk["data"]) == b"cde"
    assert chunk["next_offset"] == 5
    assert not chunk["eof"]
    with pytest.raises(ValueError, match="exports or logs"):
        server.read_artifact_chunk("instance", "simulation_settings.toml", 0, 3)


def test_project_upload_rejects_traversal(tmp_path):
    server = Server()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("../outside.txt", "unsafe")
    upload_id = server.begin_project_upload(str(tmp_path), "project")
    server.upload_project_chunk(upload_id, 0, base64.b64encode(data.getvalue()).decode("ascii"))
    with pytest.raises(ValueError, match="Unsafe archive"):
        server.finish_project_upload(upload_id)
    server.cancel_project_upload(upload_id)
    assert not (tmp_path / "outside.txt").exists()


def test_mcp_exposes_simulation_lifecycle(tmp_path):
    class Manager:
        def __init__(self):
            self.instances = {}

        def create(self, project_path):
            self.instances["instance-1"] = project_path
            return "instance-1"

        def list_instances(self):
            return list(self.instances)

        def call(self, instance_id, command):
            assert instance_id in self.instances
            return {"status": "ready"} if command == "status" else {"Buses_PU": {"153": 1.0}}

        def delete(self, instance_id):
            del self.instances[instance_id]

        def close(self):
            self.instances.clear()

    async def exercise_server():
        server = Server(manager=Manager())
        async with fastmcp.Client(server.mcp) as client:
            tools = {tool.name for tool in await client.list_tools()}
            assert {"create_instance", "list_instances", "get_status", "run_step",
                    "query_results", "delete_instance"} <= tools
            created = await client.call_tool("create_instance", {"project_path": str(tmp_path)})
            instance_id = created.data
            assert instance_id == "instance-1"
            status = await client.call_tool("get_status", {"instance_id": instance_id})
            assert status.data == {"status": "ready"}
            step = await client.call_tool("run_step", {"instance_id": instance_id})
            assert step.data == {"Buses_PU": {"153": 1.0}}
            await client.call_tool("delete_instance", {"instance_id": instance_id})
            instances = await client.call_tool("list_instances", {})
            assert instances.data == []
            upload = await client.call_tool(
                "begin_project_upload",
                {"parent_directory": str(tmp_path), "project_name": "uploaded"},
            )
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                archive.writestr("simulation_settings.toml", "[simulation]")
            await client.call_tool("upload_project_chunk", {
                "upload_id": upload.data, "offset": 0,
                "data": base64.b64encode(data.getvalue()).decode("ascii"),
            })
            result = await client.call_tool("finish_project_upload", {"upload_id": upload.data})
            assert result.data == str(tmp_path / "uploaded")

    asyncio.run(exercise_server())


def test_mcp_runs_real_simulator(example_project):
    project = example_project("static_example")

    async def exercise_server():
        server = Server()
        async with fastmcp.Client(server.mcp) as client:
            created = await client.call_tool("create_instance", {"project_path": str(project)})
            instance_id = created.data
            step = await client.call_tool("run_step", {"instance_id": instance_id})
            assert step.data["Buses_PU"]
            results = await client.call_tool("query_results", {"instance_id": instance_id})
            assert results.data == step.data
            await client.call_tool("delete_instance", {"instance_id": instance_id})

    asyncio.run(exercise_server())
