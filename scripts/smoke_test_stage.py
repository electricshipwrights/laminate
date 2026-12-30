#!/usr/bin/env python3
"""Smoke-test a built `lam-stage` release binary over its Unix domain socket (`lamx view` protocol).

Starts `lam-stage --headless --socket <sock> --allow-root <work>` and verifies buffer writes/reads,
3D STL mesh viewing, 2D plotting, offscreen PNG snapshot capture, and (when `--expect-bundle` is
passed) that the bundled `sdf_raymarch` viewer plugin loaded cleanly.

usage: smoke_test_stage.py <lam-stage> [--plugin DIR.lamp ...] [--expect-bundle NAME]
"""

import argparse
import base64
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

START_TIMEOUT = 30.0
REPLY_TIMEOUT = 60.0


class StageDied(Exception):
    pass


class Stage:
    def __init__(self, binary, work, plugins):
        self.sock_path = os.path.join(work, "stage.sock")
        args = [binary, "--headless", "--socket", self.sock_path, "--allow-root", work]
        for p in plugins:
            args += ["--plugin", p]
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=work,
        )
        self.stderr = []
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.proc.stderr:
            self.stderr.append(line.decode(errors="replace"))

    def wait_ready(self):
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                code = self.proc.returncode
                how = signal.Signals(-code).name if code < 0 else f"exit status {code}"
                raise StageDied(f"lam-stage ended before socket was ready ({how})")
            if os.path.exists(self.sock_path):
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(1.0)
                        s.connect(self.sock_path)
                        return
                except OSError:
                    pass
            time.sleep(0.05)
        raise StageDied(f"socket {self.sock_path} not ready within {START_TIMEOUT}s")

    def tool(self, name, **arguments):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(REPLY_TIMEOUT)
                s.connect(self.sock_path)
                payload = (json.dumps({"tool": name, "arguments": arguments}) + "\n").encode()
                s.sendall(payload)
                buf = b""
                while b"\n" not in buf:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
        except (OSError, TimeoutError) as err:
            raise StageDied(f"socket error during {name}: {err}") from err
        if not buf:
            raise StageDied(f"lam-stage closed socket without replying to {name}")
        resp = json.loads(buf.split(b"\n", 1)[0].decode())
        text = "".join(c.get("text", "") for c in resp.get("content", []) if c.get("type") == "text")
        if resp.get("isError"):
            raise AssertionError(f"{name}: {text[:400]}")
        parsed = json.loads(text) if text else resp
        imgs = [c.get("data") for c in resp.get("content", []) if c.get("type") == "image" and c.get("data")]
        if imgs and isinstance(parsed, dict):
            parsed["_png_bytes"] = len(base64.b64decode(imgs[0]))
        return parsed

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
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


def check_mesh_and_snapshot(stage, work):
    path = os.path.join(work, "tetrahedron.stl")
    write_tetrahedron_stl(path)
    opened = stage.tool("open_view_mesh", path=path, id="smoke_mesh", width=160, height=120, focus=False)
    views = stage.tool("list_views")
    assert "smoke_mesh" in json.dumps(views), "the mesh view is not listed"
    snap_path = os.path.join(work, "smoke_mesh.png")
    snap = stage.tool("snapshot", id="smoke_mesh", width=160, height=120, ssaa=1, out_path=snap_path)
    assert snap.get("_png_bytes", 0) > 100 and os.path.isfile(snap_path), "snapshot did not emit a PNG"
    return f"mesh open ({opened.get('triangleCount', '?')} tris), snapshot {snap['_png_bytes']} B"


def check_plot_and_close(stage, work):
    opened = stage.tool(
        "open_view_plot",
        id="smoke_plot",
        title="GZ",
        series=[{"name": "GZ", "kind": "line", "x": [0.0, 10.0, 20.0], "y": [0.0, 0.15, 0.25]}],
        focus=False,
    )
    assert opened.get("seriesCount") == 1
    closed = stage.tool("close_all_views")
    assert closed.get("closed", 0) >= 2
    return f"plot opened and {closed['closed']} views closed"


def check_bundle(stage, bundle_name):
    info = stage.tool("stage_info")
    bundles = info.get("bundles") or []
    assert bundle_name in bundles, f"expected bundle {bundle_name!r} in {bundles!r}"
    return f"bundle {bundle_name!r} loaded ({info.get('gpuName', '?')})"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("binary", help="path to a built lam-stage")
    parser.add_argument("--plugin", action="append", default=[], help="a .lamp bundle to load (repeatable)")
    parser.add_argument("--expect-bundle", action="append", default=[], help="verify this bundle is loaded via stage_info")
    args = parser.parse_args(argv)
    for path in [args.binary, *args.plugin]:
        if path and not os.path.exists(path):
            parser.error(f"not found: {path}")

    checks = [
        ("write and read a buffer", check_buffers),
        ("open a mesh view and capture snapshot", check_mesh_and_snapshot),
        ("open a plot view and close all views", check_plot_and_close),
    ]
    for b in args.expect_bundle:
        checks.append((f"verify bundled plugin {b}", lambda stage, work, bn=b: check_bundle(stage, bn)))

    failures = 0
    with tempfile.TemporaryDirectory(prefix="lam-stage-smoke-") as work:
        work = os.path.realpath(work)
        stage = Stage(os.path.abspath(args.binary), work, [os.path.abspath(p) for p in args.plugin])
        try:
            stage.wait_ready()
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
