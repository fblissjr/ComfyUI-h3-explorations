#!/usr/bin/env python3
"""Check the gate for a GPU job that runs outside the `:8188` queue (`bench/_lib/gpu_gate.py`).

Claims, i.e. what breaks if a case is deleted:

- peers: a process on the card counts as a peer only when it is not this one, not the ComfyUI server,
  and above the limit; a line `nvidia-smi` did not mean as a row is skipped, not crashed on.
- server: a running or a waiting prompt refuses, an idle queue passes, and a server that does not
  answer is not treated as busy.
- lock: a second job is refused while the first holds the lock, in this process and from another one,
  and the lock is free again once the holder leaves, also when it leaves by an error.
- lock errors: a held lock reported as EACCES, which is what a network mount gives, refuses like any
  other held lock, and an error that is not a held lock still refuses instead of crashing.
- lock path: `$H3_GPU_LOCK` wins, then the output folder, then the system temp folder.

No card and no server are touched: the peer and queue cases feed the gate its inputs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import case, finish, gpu_gate, refused  # noqa: E402

SMI = """\
4242, python, 21000
777, /usr/bin/python3, 30000
900, Xorg, 300
not a row
1001, python, n/a
5150, python, 9000
"""
CMDLINES = {4242: "python bench/control_vectors.py talisman", 777: "python /srv/ComfyUI/main.py --listen",
            900: "Xorg", 5150: "python bench/encoder_lens.py"}


def peers_are_filtered() -> None:
    apps = gpu_gate.parse_compute_apps(SMI)
    assert [a["pid"] for a in apps] == [4242, 777, 900, 5150], apps
    peers = gpu_gate.peer_jobs(apps=apps, my_pid=5150, cmdline_of=lambda pid: CMDLINES.get(pid, ""))
    assert [p["pid"] for p in peers] == [4242], f"peers should be the other job alone, got {peers}"
    none = gpu_gate.peer_jobs(apps=apps, my_pid=4242, cmdline_of=lambda pid: CMDLINES.get(pid, ""))
    assert [p["pid"] for p in none] == [5150]
    assert gpu_gate.peer_jobs(apps=[], my_pid=1) == []
    raised = gpu_gate.peer_jobs(limit_mb=25000.0, apps=apps, my_pid=5150, cmdline_of=lambda pid: CMDLINES.get(pid, ""))
    assert raised == [], "a peer below the limit was counted"


def server_states() -> None:
    assert gpu_gate.refuse_if_server_busy(queue=(0, 0)) is True
    refused(lambda: gpu_gate.refuse_if_server_busy(queue=(1, 0)), "busy", "running=1")
    refused(lambda: gpu_gate.refuse_if_server_busy(queue=(0, 2)), "busy", "pending=2")
    # a port nothing listens on: down is an answer, and it is not "busy"
    assert gpu_gate.server_queue("http://127.0.0.1:9", timeout=0.5) is None
    assert gpu_gate.refuse_if_server_busy("http://127.0.0.1:9") is False


def lock_excludes() -> None:
    with tempfile.TemporaryDirectory(prefix="h3_gpu_gate_") as tmp:
        path = Path(tmp) / "job.lock"
        probe = [sys.executable, "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); from _lib import gpu_gate\n"
                 "try:\n"
                 "    with gpu_gate.job_lock('probe', path=sys.argv[2]): print('held')\n"
                 "except gpu_gate.Refused as exc: raise SystemExit(str(exc))\n",
                 str(BENCH_DIR), str(path)]
        with gpu_gate.job_lock("first", path=path) as held:
            assert held == path and path.is_file()
            refused(lambda: gpu_gate.job_lock("second", path=path).__enter__(), "another GPU job", "second")
            refused(probe, "another GPU job", "probe")
        after = subprocess.run(probe, capture_output=True, text=True)
        assert after.returncode == 0 and "held" in after.stdout, f"the lock was not released: {after.stderr}"
        try:
            with gpu_gate.job_lock("crashes", path=path):
                raise KeyError("the job failed")
        except KeyError:
            pass
        with gpu_gate.job_lock("next", path=path):
            pass
        refused(lambda: gpu_gate.job_lock("nowhere", path=Path(tmp) / "missing" / "job.lock").__enter__(), "cannot open")

        # held for the life of the process: a second call here is a no-op, another process is refused
        kept = Path(tmp) / "kept.lock"
        assert gpu_gate.hold_job_lock("cli job", path=kept) == gpu_gate.hold_job_lock("cli job", path=kept)
        probe[-1] = str(kept)
        refused(probe, "another GPU job", "probe")
        gpu_gate._held.pop(kept.absolute()).__exit__(None, None, None)


def lock_errors_all_refuse() -> None:
    """A network mount reports a held lock as EACCES, not EWOULDBLOCK; neither may escape as a crash."""
    import errno

    real = gpu_gate.fcntl.flock

    def failing(code: int):
        def flock(fd: int, op: int) -> None:
            if op & gpu_gate.fcntl.LOCK_UN:
                return real(fd, op)
            raise OSError(code, os.strerror(code))
        return flock

    with tempfile.TemporaryDirectory(prefix="h3_gpu_gate_") as tmp:
        path = Path(tmp) / "job.lock"
        try:
            for code in (errno.EACCES, errno.EAGAIN):
                gpu_gate.fcntl.flock = failing(code)
                refused(lambda: gpu_gate.job_lock("held", path=path).__enter__(), "another GPU job", "held")
            gpu_gate.fcntl.flock = failing(errno.ENOLCK)
            refused(lambda: gpu_gate.job_lock("no locks", path=path).__enter__(), "cannot take", gpu_gate.LOCK_ENV)
        finally:
            gpu_gate.fcntl.flock = real
        with gpu_gate.job_lock("after", path=path):
            pass


def lock_path_order() -> None:
    saved = {k: os.environ.get(k) for k in (gpu_gate.LOCK_ENV, "H3_OUTPUT_DIR")}
    try:
        with tempfile.TemporaryDirectory(prefix="h3_gpu_gate_") as tmp:
            os.environ[gpu_gate.LOCK_ENV] = str(Path(tmp) / "named.lock")
            os.environ["H3_OUTPUT_DIR"] = tmp
            assert gpu_gate.lock_path() == Path(tmp) / "named.lock"
            del os.environ[gpu_gate.LOCK_ENV]
            assert gpu_gate.lock_path() == Path(tmp) / gpu_gate.LOCK_NAME
            os.environ["H3_OUTPUT_DIR"] = str(Path(tmp) / "not_there")
            assert gpu_gate.lock_path() == Path(tempfile.gettempdir()) / gpu_gate.LOCK_NAME
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    case("peers: not this process, not the server, above the limit", peers_are_filtered)
    case("server: busy refuses, idle passes, down is not busy", server_states)
    case("lock: a second job is refused until the first leaves", lock_excludes)
    case("lock: every way the lock can fail to be taken is a refusal", lock_errors_all_refuse)
    case("lock path: the named file, then the output folder, then temp", lock_path_order)
    sys.exit(finish())
