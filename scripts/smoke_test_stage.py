#!/usr/bin/env python3
"""Smoke-test a built `lam-stage` binary by driving its headless MCP server.

The unit tests run a debug build. This runs the binary that ships, which is compiled with
optimisation, and that has behaved differently: in the 0.1.25 release, `LamBufferTable.writeBytes`
was miscompiled so that every caller saw a successful write as a thrown error, and opening a CAD
file crashed the app. Nothing in a debug build shows that.

It checks the paths that put bytes into buffers: writing and reading a buffer, loading a file into
a buffer, and opening a mesh in a view. Given `--cad`, it also opens that STEP / IGES / 3DM file
through `cad_import` and bakes an SDF brick from it, which needs the laminate-physics plugins:
the ones bundled in a packaged `Lam Studio.app` load by themselves, a bare binary needs `--plugin`.

usage: smoke_test_stage.py <lam-stage> [--cad FILE] [--plugin DIR.lamp ...]
"""

import argparse
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading

REPLY_TIMEOUT = 300  # seconds; the first kernel call compiles shaders


class StageDied(Exception):
    pass


class Stage:
    def __init__(self, binary, work, plugins):
        args = [binary, "mcp", "--headless", "--allow-root", work]
        for p in plugins:
            args += ["--plugin", p]
        env = dict(os.environ, LAM_STAGE_SOCKET=os.path.join(work, "stage.sock"))
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=work, env=env)
        self.stderr = []
        threading.Thread(target=self._drain, daemon=True).start()
        self.next_id = 0

    def _drain(self):
        for line in self.proc.stderr:
            self.stderr.append(line.decode(errors="replace"))

    def _read_reply(self, want_id):
        box = {}

        def read():
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    return
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("id") == want_id:
                    box["reply"] = msg
                    return

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(REPLY_TIMEOUT)
        if "reply" in box:
            return box["reply"]
        if reader.is_alive():
            self.proc.kill()
            raise StageDied(f"no reply within {REPLY_TIMEOUT} s")
        code = self.proc.wait(timeout=30)
        how = signal.Signals(-code).name if code < 0 else f"exit status {code}"
        raise StageDied(f"lam-stage ended with {how}")

    def request(self, method, params=None, notify=False):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self.next_id += 1
            msg["id"] = self.next_id
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            self.proc.stdin.flush()
        except BrokenPipeError:
            raise StageDied("lam-stage closed its input")
        return None if notify else self._read_reply(self.next_id)

    def tool(self, name, **arguments):
        """A tool's JSON result. Raises AssertionError when the tool reports an error."""
        reply = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in reply:
            raise AssertionError(f"{name}: {json.dumps(reply['error'])[:400]}")
        result = reply.get("result") or {}
        text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        if result.get("isError"):
            raise AssertionError(f"{name}: {text[:400]}")
        try:
            return json.loads(text)
        except ValueError:
            return {"text": text}

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()


def write_tetrahedron_stl(path):
    """A binary STL: four triangles, 284 bytes."""
    a, b, c, d = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    with open(path, "wb") as out:
        out.write(b"lam-stage smoke test".ljust(80, b" "))
        out.write(struct.pack("<I", 4))
        for tri in ((a, c, b), (a, b, d), (a, d, c), (b, c, d)):
            out.write(struct.pack("<3f", 0.0, 0.0, 0.0))
            for v in tri:
                out.write(struct.pack("<3f", *v))
            out.write(struct.pack("<H", 0))


def check_buffers(stage, work):
    values = [float(i) * 0.5 for i in range(64)]
    buf = stage.tool("alloc_buffer", dtype="f32", length=len(values))
    wrote = stage.tool("write_buffer", id=buf["id"], values=values)
    assert wrote.get("bytesWritten") == 4 * len(values), f"write_buffer wrote {wrote.get('bytesWritten')} bytes"
    back = stage.tool("read_buffer", id=buf["id"], count=len(values))
    assert back.get("values") == values, "read_buffer did not return what write_buffer wrote"
    return f"{len(values)} values written and read back"


def check_load_file(stage, work):
    values = [float(i) for i in range(48)]
    path = os.path.join(work, "values.bin")
    with open(path, "wb") as out:
        out.write(struct.pack(f"<{len(values)}f", *values))
    loaded = stage.tool("load_file", path=path, dtype="f32")
    back = stage.tool("read_buffer", id=loaded["id"], count=len(values))
    assert back.get("values") == values, "load_file did not load the file's values"
    return f"{len(values)} values loaded from a file"


def check_mesh(stage, work):
    path = os.path.join(work, "tetrahedron.stl")
    write_tetrahedron_stl(path)
    opened = stage.tool("open_view_mesh", path=path, id="smoke_mesh", focus=False)
    views = stage.tool("list_views")
    assert "smoke_mesh" in json.dumps(views), "the mesh view is not listed"
    return f"mesh view open ({opened.get('triangleCount', '?')} triangles)"


def check_cad(stage, work, cad):
    path = os.path.join(work, os.path.basename(cad))
    shutil.copyfile(cad, path)
    mesh = stage.tool("provide_from_file", path=path, open_view=True, focus=False)
    assert mesh.get("artifactKind") == "mesh", f"expected a mesh, got {mesh.get('artifactKind')!r}"
    assert mesh.get("triangleCount", 0) > 0, "the CAD file produced no triangles"
    assert mesh.get("viewId"), "the CAD mesh did not open in a view"
    brick = stage.tool("provide_from_file", path=path, provides="sdf_brick")
    assert brick.get("artifactKind") == "sdf_brick", f"expected an SDF brick, got {brick.get('artifactKind')!r}"
    # The brick was made without a view. Its row is data, and says which viewers show it.
    row = brick.get("openedFile") or {}
    assert row.get("id") and row.get("viewers"), f"the baked brick's row lists no viewers: {json.dumps(row)[:300]}"
    shown = stage.tool("open_view_data", path=row["id"], focus=False)
    assert shown.get("viewer") == row["viewers"][0], f"expected the viewer {row['viewers'][0]!r}, got {shown.get('viewer')!r}"
    views = stage.tool("list_views").get("views", [])
    assert any(v.get("id") == shown.get("id") and v.get("source") == row["id"] for v in views), "the brick's view is not listed as showing its row"
    return f"{mesh['triangleCount']} triangles, baked: {brick.get('summary', 'ok')}, shown with {shown['viewer']}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("binary", help="path to a built lam-stage")
    parser.add_argument("--cad", help="a STEP, IGES or 3DM file to open through cad_import and bake")
    parser.add_argument("--plugin", action="append", default=[], help="a .lamp bundle to load (repeatable)")
    args = parser.parse_args(argv)
    for path in [args.binary, args.cad, *args.plugin]:
        if path and not os.path.exists(path):
            parser.error(f"not found: {path}")

    checks = [("write and read a buffer", check_buffers), ("load a file into a buffer", check_load_file), ("open a mesh in a view", check_mesh)]
    if args.cad:
        cad = os.path.abspath(args.cad)
        checks.append(("open a CAD file and bake it", lambda stage, work: check_cad(stage, work, cad)))

    failures = 0
    with tempfile.TemporaryDirectory(prefix="lam-stage-smoke-") as work:
        work = os.path.realpath(work)
        stage = Stage(os.path.abspath(args.binary), work, [os.path.abspath(p) for p in args.plugin])
        try:
            hello = stage.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "smoke-test", "version": "1"}})
            assert "result" in hello, f"initialize failed: {json.dumps(hello)[:300]}"
            stage.request("notifications/initialized", notify=True)
            for name, check in checks:
                try:
                    print(f"ok    {name}: {check(stage, work)}", flush=True)
                except AssertionError as err:
                    failures += 1
                    print(f"FAIL  {name}: {err}", flush=True)
        except StageDied as err:
            failures += 1
            print(f"FAIL  {err}", flush=True)
            tail = [line for line in stage.stderr if not line.startswith("objc[")][-12:]
            sys.stdout.write("".join(tail))
        finally:
            stage.close()
    print("smoke test passed" if failures == 0 else f"smoke test FAILED ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
