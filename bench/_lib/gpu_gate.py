"""One gate for a GPU job that runs outside the `:8188` queue.

    from _lib import gpu_gate

    gpu_gate.refuse_if_peers()
    gpu_gate.refuse_if_server_busy()
    with gpu_gate.job_lock("lens sweep"):
        ...  # load models, render

A graph queued on `:8188` needs none of this: the server runs one prompt at a time. A script that loads
a model in its own process does, because nothing else stops two of them, or one of them and a render,
from landing on the card together. Three questions, each its own function, so a caller that has a
reason to skip one says so at the call:

`refuse_if_peers`
    Is another process, not the ComfyUI server, already holding memory on the card? Moved here from
    `bench/control_vector/talisman.py`, which keeps its `--allow-shared-gpu` switch.

`refuse_if_server_busy`
    Is the server rendering or about to? A server that does not answer counts as not busy: it is down,
    so the card is not its.

`job_lock`
    Is another job of this kind starting right now? The peer check cannot see a job that has not
    allocated yet; the lock closes that window. It is an advisory `flock` on one file, so it is released
    when the holder exits however it exits, and a stale lock cannot be left behind.

Nothing here imports torch or ComfyUI.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import subprocess
import tempfile
import urllib.request
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Callable, Generator

#: A peer below this is a desktop compositor or an idle context, not a job. inherited from the check in
#: `bench/control_vector/talisman.py` that this replaces.
PEER_LIMIT_MB = 1500.0

DEFAULT_COMFY_URL = "http://127.0.0.1:8188"

#: Names the lock file. Set it to put the lock somewhere every job can reach.
LOCK_ENV = "H3_GPU_LOCK"
LOCK_NAME = ".h3_gpu_job.lock"

#: What `flock` reports when another process holds the lock, by filesystem.
CONTENTION_ERRNOS = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES})


class Refused(RuntimeError):
    """The card is not free for this job. The message says who holds it."""


# ------------------------------------------------------------------ peers

def parse_compute_apps(text: str) -> list[dict[str, Any]]:
    """Rows of `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`."""
    apps: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            apps.append({"pid": int(parts[0]), "name": parts[1], "mem_mb": float(parts[2])})
        except ValueError:
            continue
    return apps


def _compute_apps() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        ).stdout
    except Exception:  # noqa: BLE001 - no nvidia-smi, no card to share
        return []
    return parse_compute_apps(out)


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_text(errors="ignore").replace("\x00", " ")
    except Exception:  # noqa: BLE001 - gone, or not ours to read
        return ""


def is_comfy_server(cmdline: str) -> bool:
    """Whether a command line is the ComfyUI server, which the queue check answers for."""
    return "main.py" in cmdline and "ComfyUI" in cmdline


def peer_jobs(
    limit_mb: float = PEER_LIMIT_MB,
    *,
    apps: list[dict[str, Any]] | None = None,
    my_pid: int | None = None,
    cmdline_of: Callable[[int], str] = _cmdline,
) -> list[dict[str, Any]]:
    """Processes on the card that are not this one, not the ComfyUI server, and hold more than `limit_mb`."""
    me = os.getpid() if my_pid is None else my_pid
    peers = []
    for app in _compute_apps() if apps is None else apps:
        pid, mem = int(app["pid"]), float(app["mem_mb"])
        if pid == me or mem <= limit_mb:
            continue
        if is_comfy_server(cmdline_of(pid) or str(app["name"])):
            continue
        peers.append(app)
    return peers


def refuse_if_peers(limit_mb: float = PEER_LIMIT_MB) -> None:
    """Raise `Refused` when `peer_jobs` finds one."""
    peers = peer_jobs(limit_mb)
    if peers:
        first = peers[0]
        raise Refused(
            f"Another CUDA job is active on the GPU (pid={first['pid']}, mem={float(first['mem_mb']):.0f} MiB); "
            "refusing to collide (pass --allow-shared-gpu only if intentional)."
        )


# ------------------------------------------------------------------ the server

def comfy_url() -> str:
    return (os.environ.get("H3_COMFY_URL") or os.environ.get("COMFY_URL") or DEFAULT_COMFY_URL).rstrip("/")


def server_queue(base_url: str | None = None, *, timeout: float = 5.0) -> tuple[int, int] | None:
    """`(running, pending)` on the server's queue, or None when it does not answer."""
    try:
        with urllib.request.urlopen(f"{base_url or comfy_url()}/queue", timeout=timeout) as resp:
            q = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - down is an answer
        return None
    return len(q.get("queue_running") or []), len(q.get("queue_pending") or [])


def refuse_if_server_busy(base_url: str | None = None, *, queue: tuple[int, int] | None = None) -> bool:
    """Raise `Refused` when the server has a prompt running or waiting. True when it answered and is idle."""
    state = server_queue(base_url) if queue is None else queue
    if state is None:
        return False
    running, pending = state
    if running or pending:
        raise Refused(
            f"ComfyUI at {base_url or comfy_url()} is busy (running={running}, pending={pending}); not touching the card"
        )
    return True


def free_server(base_url: str | None = None, *, timeout: float = 15.0) -> None:
    """Ask an idle server to unload its models. Call after `refuse_if_server_busy` returned True."""
    req = urllib.request.Request(
        f"{base_url or comfy_url()}/free",
        data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout):
        pass


# ------------------------------------------------------------------ the lock

def lock_path() -> Path:
    """The lock file: `$H3_GPU_LOCK`, else under `$H3_OUTPUT_DIR`, else the system temp folder.

    The output folder comes first of the two defaults because every GPU job writes there, whoever
    started it, while a service with a private temp folder would not see a lock under the shared one.
    Importing `_lib` loads `h3.env`, so every caller that has one resolves the same folder.
    """
    named = os.environ.get(LOCK_ENV)
    if named:
        return Path(named)
    out = os.environ.get("H3_OUTPUT_DIR")
    if out and Path(out).is_dir():
        return Path(out) / LOCK_NAME
    return Path(tempfile.gettempdir()) / LOCK_NAME


@contextmanager
def job_lock(job: str, *, path: Path | None = None) -> Generator[Path, None, None]:
    """Hold the GPU job lock for the block, or raise `Refused` at once when another job holds it.

    `job` names this job in the refusal another caller reads. The file is opened read-only, which is
    all `flock` needs, so a job run by another user can take the lock on a file it cannot write.
    """
    target = lock_path() if path is None else Path(path)
    try:
        fd = os.open(target, os.O_RDONLY | os.O_CREAT, 0o666)
    except OSError as exc:
        raise Refused(f"cannot open the GPU job lock {target}: {exc.strerror}; set ${LOCK_ENV}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            # Any failure here means the lock was not taken, so the job must not start. A held lock
            # is EWOULDBLOCK on a local disk; a network mount turns flock into a byte-range lock and
            # reports the same conflict as EACCES, and not every time (seen on the CIFS output mount,
            # 2026-12-03). fcntl(2) allows either for a conflict.
            if exc.errno in CONTENTION_ERRNOS:
                raise Refused(
                    f"another GPU job holds {target}; {job} will not start beside it. Wait for it to finish."
                ) from exc
            raise Refused(
                f"cannot take the GPU job lock {target}: {exc.strerror}; {job} will not start without it. "
                f"Set ${LOCK_ENV} to a file on a local disk."
            ) from exc
        try:
            yield target
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


_held: dict[Path, AbstractContextManager[Path]] = {}


def hold_job_lock(job: str, *, path: Path | None = None) -> Path:
    """Take the GPU job lock and keep it until this process exits. Raises `Refused` like `job_lock`.

    For a command-line job whose GPU work is the rest of the process: one call, no block to indent.
    Calling it again in the same process is a no-op, so a command that runs twice in one interpreter
    does not refuse itself.
    """
    target = (lock_path() if path is None else Path(path)).absolute()
    if target not in _held:
        holder = job_lock(job, path=target)
        holder.__enter__()
        _held[target] = holder  # the open file keeps the lock; the OS drops it at exit
    return target
