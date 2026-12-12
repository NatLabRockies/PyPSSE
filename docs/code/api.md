# MCP server

Install `NREL-pypsse[server]` with Python 3.10 or newer and run `pypsse serve`.
Connect an MCP client to `http://127.0.0.1:9090/mcp`. Each instance runs in a
separate process. The `create_instance` tool takes a project directory on the
server, and the other tools list, run, step, query, and close instances.

The server has no authentication. Bind only to a trusted interface. The old
REST and WebSocket APIs are no longer provided.

To upload a ZIP project, call `begin_project_upload` with a server-side parent
directory and a new project name. Append base64-encoded chunks of at most
1 MiB with `upload_project_chunk`, passing the returned byte offset each time.
Call `finish_project_upload` to extract it, or `cancel_project_upload` to
discard it. The returned directory can be passed to `create_instance`.

Use `list_artifacts` to find result and log paths for an active instance.
`read_artifact_chunk` returns base64-encoded data, `next_offset`, and `eof`;
request successive chunks until `eof` is true. Downloads are restricted to
the project's exports and logs directories, with chunks at most 1 MiB.