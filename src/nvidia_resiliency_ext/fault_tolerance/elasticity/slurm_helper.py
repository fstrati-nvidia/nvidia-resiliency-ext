# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Slurm helper: runs the Slurm commands the Slurm ClusterManager (CM) asks for.

The CM runs inside the container, which has no Slurm client. So array task 0's batch script runs
this helper on the host, in the background, next to the segment-health poller:

    python3 slurm_helper.py --dir <job dir>/cluster --array-job-id "$SLURM_ARRAY_JOB_ID" \\
        --probe-arg=--segment=16 --probe-arg=--exclusive --supervise &

With ``--supervise``, the process started is a small supervisor: it runs the helper as a child
process, and restarts it whenever it exits, after a wait that grows from 10 s to 5 min. SIGTERM to
the supervisor (e.g. from the batch script's exit trap) ends both. The helper exits on its own if
the supervisor is gone (e.g. killed with SIGKILL). A restarted helper starts from scratch: it
applies the current ``desired.json`` again.

It uses the Python standard library only (the host has no NVRx), and the CM imports it for the
file format. The two talk through two JSON files in ``--dir``; each has one writer, which writes
a temporary file and renames it, so the reader never sees a half-written file.

``desired.json``, written by the CM: the state it wants. Each new version has a higher ``seq``.

    {"seq": 7,
     "throttle": 97,                       # array tasks that may run at once; null: leave it
     "end_tasks": ["40", "41"],            # tasks to end; ended ones are skipped
     "probes": [{"id": 3, "nodes": 32}]}   # run once each, in id order

``observed.json``, written by the helper every ``--interval`` seconds, even when nothing changed:

    {"format": 1,
     "written_at": 1766070000.0,           # time.time() of this write: the heartbeat
     "poll": 42,                           # polls since the helper started
     "applied_seq": 7,                     # the last desired version fully applied
     "observed_at": 1766069999.5,          # when the tasks below were read; null if never
     "throttle": 97,                       # null if unknown
     "tasks": [{"id": "5", "state": "RUNNING", "reason": null, "start": null,
                "nodes": ["node01", "node02"]}, ...],
     "throttled": 9800,                    # pending tasks the throttle holds back
     "drained_nodes": ["node07"],          # the job's nodes that Slurm drains
     "probes": [{"id": 3, "nodes": 32, "start": 1766070300.0, "probed_at": 1766070001.2,
                 "error": null}],          # the latest result for each node count
     "last_probe_id": 3,                   # every probe up to this id has run
     "errors": ["..."]}                    # from this poll

``tasks`` holds the tasks that haven't ended, in index order, except the pending ones the throttle
holds back, which are counted in ``throttled``. Those are the pending tasks beyond the throttle's
free slots (the throttle minus the started tasks; the lowest indices get the slots). Slurm reports
one reason for all pending tasks, the first limit that blocks (e.g. a QOS limit), so the reason
can't tell them apart. Without a throttle, the tasks with reason ``JobArrayTaskLimit`` count.
``state`` is Slurm's (PENDING, RUNNING, COMPLETING, ...); ``reason`` is null if Slurm gives none;
``start`` is Slurm's start estimate as ``time.time()``.

Applying a desired version, in this order:

1. Run the probes not run yet: ``sbatch --test-only`` with the job's partition, account, QOS,
   reservation and time limit, plus the ``--probe-arg`` options (e.g. ``--segment``). Nothing is
   allocated.
2. Set the throttle, and read it back. If it isn't what was asked, stop here and retry at the next
   poll: ending tasks while the throttle is too high would let Slurm start others in their place.
3. ``scancel`` the tasks to end that haven't ended yet. The control task (task 0) is never ended.

Then ``applied_seq`` becomes the version's ``seq``. Whether a Slurm command reported success
counts for little; the CM checks the state that ``observed.json`` reports.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import signal
import subprocess  # nosec B404 - fixed Slurm commands, without a shell
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DESIRED_FILE = "desired.json"
OBSERVED_FILE = "observed.json"
FORMAT = 1
# The pending reason of tasks that wait only for the array throttle.
THROTTLE_REASON = "JobArrayTaskLimit"
# States of tasks that don't take a throttle slot: not started, or finished (a task that is
# COMPLETING has ended; only its cleanup is left).
_NOT_HOLDING_THROTTLE = {"PENDING", "COMPLETING"}
DEFAULT_INTERVAL = 10.0
COMMAND_TIMEOUT = 30.0
# Probe results kept in observed.json.
MAX_PROBES = 32
# --supervise: the wait before restarting the helper, (first, longest) in seconds.
SUPERVISE_FIRST_WAIT = 10.0
SUPERVISE_LONGEST_WAIT = 300.0

Runner = Callable[[Sequence[str]], Tuple[int, str, str]]


def log(message: str) -> None:
    print(f"[slurm_helper {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


# --- Files -----------------------------------------------------------------------------------------


def read_json(path: str) -> Optional[Dict[str, Any]]:
    """Return the file's JSON object, or None if the file doesn't exist.

    Raises:
        ValueError: if it isn't a JSON object.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    """Write a temporary file next to ``path``, then rename it over ``path``."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


# --- Parsing Slurm's output ------------------------------------------------------------------------


def expand_hostlist(hostlist: str) -> List[str]:
    """Expand a Slurm hostlist such as ``node[01-03,07],gpu-a[1-2]b`` into host names."""
    hosts: List[str] = []
    for name in _split_top_level(hostlist):
        parts = re.split(r"\[([^\]]*)\]", name)
        # parts alternates: text, ranges, text, ranges, ..., text
        choices: List[List[str]] = []
        for i, part in enumerate(parts):
            choices.append(_expand_ranges(part) if i % 2 else [part])
        hosts.extend("".join(combo) for combo in itertools.product(*choices))
    return hosts


def _split_top_level(hostlist: str) -> List[str]:
    names, depth, current = [], 0, ""
    for char in hostlist.strip():
        if char == "," and depth == 0:
            names.append(current)
            current = ""
            continue
        depth += char == "["
        depth -= char == "]"
        current += char
    if current:
        names.append(current)
    return [name for name in names if name]


def _expand_ranges(ranges: str) -> List[str]:
    values: List[str] = []
    for item in ranges.split(","):
        if "-" in item:
            low, high = item.split("-", 1)
            width = len(low)
            values.extend(str(n).zfill(width) for n in range(int(low), int(high) + 1))
        else:
            values.append(item)
    return values


def parse_slurm_time(value: str) -> Optional[float]:
    """Convert Slurm's local time (``2026-12-18T14:05:00``) to ``time.time()``; None if none."""
    try:
        return time.mktime(time.strptime(value.strip(), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None  # N/A, Unknown, ...


def parse_scontrol_fields(text: str) -> Dict[str, str]:
    """Parse ``scontrol show job --oneliner`` output into its Key=Value fields."""
    fields: Dict[str, str] = {}
    for token in text.split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields.setdefault(key, value)
    return fields


_PROBE_START = re.compile(r"to start at (\S+)")


# --- Slurm -----------------------------------------------------------------------------------------


def run_command(command: Sequence[str], timeout: float = COMMAND_TIMEOUT) -> Tuple[int, str, str]:
    """Run a command; return (returncode, stdout, stderr). A timeout or missing command fails."""
    try:
        proc = subprocess.run(  # nosec B603 - fixed Slurm commands, without a shell
            list(command), capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)
    return proc.returncode, proc.stdout, proc.stderr


class SlurmHelper:
    """One helper for one array job. ``poll()`` does one round; ``serve()`` loops."""

    def __init__(
        self,
        directory: str,
        array_job_id: str,
        control_task: str = "0",
        probe_args: Sequence[str] = (),
        runner: Runner = run_command,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.directory = directory
        self.array_job_id = array_job_id
        self.control_task = control_task
        self.probe_args = list(probe_args)
        self._run = runner
        self._clock = clock
        self.poll_count = 0
        self.applied_seq = 0
        self._last_probe_id = 0
        self._probes: List[Dict[str, Any]] = []
        self._observed: Dict[str, Any] = {
            "observed_at": None,
            "throttle": None,
            "tasks": [],
            "throttled": 0,
            "drained_nodes": [],
        }
        self._job_fields: Optional[Dict[str, str]] = None

    @property
    def desired_path(self) -> str:
        return os.path.join(self.directory, DESIRED_FILE)

    @property
    def observed_path(self) -> str:
        return os.path.join(self.directory, OBSERVED_FILE)

    def poll(self) -> Dict[str, Any]:
        """Apply a new desired version, read Slurm, and write observed.json. Returns what it wrote."""
        self.poll_count += 1
        errors: List[str] = []
        try:
            desired = read_json(self.desired_path)
        except (OSError, ValueError) as e:
            desired = None
            errors.append(f"cannot read {DESIRED_FILE}: {e}")
        if desired is not None and _as_int(desired.get("seq"), 0) > self.applied_seq:
            self._apply(desired, errors)
        self._observe(errors)
        observed = {
            "format": FORMAT,
            "written_at": self._clock(),
            "poll": self.poll_count,
            "applied_seq": self.applied_seq,
            **self._observed,
            "probes": list(self._probes),
            "last_probe_id": self._last_probe_id,
            "errors": errors,
        }
        try:
            write_json_atomic(self.observed_path, observed)
        except OSError as e:
            log(f"cannot write {self.observed_path}: {e}")
        for error in errors:
            log(error)
        return observed

    def serve(self, interval: float = DEFAULT_INTERVAL, parent_pid: Optional[int] = None) -> None:
        """Poll every ``interval`` seconds. With ``parent_pid`` (the supervisor's), return once
        that process is no longer the parent: the helper never outlives its supervisor."""
        log(f"serving array job {self.array_job_id} in {self.directory} every {interval:g}s")
        while True:
            if parent_pid is not None and os.getppid() != parent_pid:
                log(f"the supervisor (pid {parent_pid}) is gone; exiting")
                return
            started = time.monotonic()
            try:
                self.poll()
            except Exception as e:  # Keep the heartbeat going.
                log(f"poll failed: {e!r}")
            time.sleep(max(0.0, interval - (time.monotonic() - started)))

    # --- Applying a desired version -------------------------------------------------------------

    def _apply(self, desired: Dict[str, Any], errors: List[str]) -> None:
        # Probes first: they don't depend on the throttle, so a throttle that won't take
        # doesn't hold them back. Each runs once, by id.
        for probe in sorted(desired.get("probes") or [], key=lambda p: _as_int(p.get("id"), 0)):
            probe_id = _as_int(probe.get("id"), 0)
            if probe_id > self._last_probe_id:
                self._probe(probe_id, _as_int(probe.get("nodes"), 0), errors)
                self._last_probe_id = probe_id
        throttle = desired.get("throttle")
        if throttle is not None:
            if not self._set_throttle(_as_int(throttle, -1), errors):
                return  # retried at the next poll; don't end tasks meanwhile
        alive = self._alive_tasks(errors)
        for task in desired.get("end_tasks") or []:
            task = str(task)
            if task == self.control_task:
                errors.append(f"refused to end task {task}: it hosts the control processes")
            elif alive is None or task in alive:
                self._end_task(task, errors)
        self.applied_seq = _as_int(desired.get("seq"), 0)

    def _set_throttle(self, throttle: int, errors: List[str]) -> bool:
        if throttle < 1:
            errors.append(f"invalid throttle {throttle}")
            return False
        if self._read_throttle(errors) == throttle:
            return True
        rc, _, err = self._run(
            [
                "scontrol",
                "update",
                f"JobId={self.array_job_id}",
                f"ArrayTaskThrottle={throttle}",
            ]
        )
        if rc != 0:
            errors.append(f"scontrol update ArrayTaskThrottle={throttle}: {err.strip()}")
        current = self._read_throttle(errors)
        if current != throttle:
            errors.append(f"throttle is {current}, not {throttle}; retrying at the next poll")
            return False
        log(f"throttle set to {throttle}")
        return True

    def _end_task(self, task: str, errors: List[str]) -> None:
        rc, _, err = self._run(["scancel", f"{self.array_job_id}_{task}"])
        if rc != 0:
            errors.append(f"scancel {self.array_job_id}_{task}: {err.strip()}")
        else:
            log(f"ended task {task}")

    def _probe(self, probe_id: int, nodes: int, errors: List[str]) -> None:
        result: Dict[str, Any] = {
            "id": probe_id,
            "nodes": nodes,
            "start": None,
            "probed_at": self._clock(),
            "error": None,
        }
        if nodes < 1:
            result["error"] = f"invalid node count {nodes}"
        else:
            rc, out, err = self._run(self._probe_command(nodes, errors))
            match = _PROBE_START.search(err + out)
            start = parse_slurm_time(match.group(1)) if match else None
            if rc != 0 or start is None:
                result["error"] = (err or out).strip() or f"sbatch --test-only exited with {rc}"
            result["start"] = start
        self._probes = [p for p in self._probes if p["nodes"] != nodes] + [result]
        self._probes = self._probes[-MAX_PROBES:]

    def _probe_command(self, nodes: int, errors: List[str]) -> List[str]:
        fields = self._control_job_fields(errors)
        command = ["sbatch", "--test-only", f"--nodes={nodes}"]
        for option, key in (
            ("partition", "Partition"),
            ("account", "Account"),
            ("qos", "QOS"),
            ("reservation", "Reservation"),
            ("time", "TimeLimit"),
        ):
            value = fields.get(key)
            if value and value not in ("(null)", "UNLIMITED", "None"):
                command.append(f"--{option}={value}")
        return command + self.probe_args + ["--wrap=true"]

    # --- Reading Slurm ----------------------------------------------------------------------------

    def _control_job_fields(self, errors: List[str]) -> Dict[str, str]:
        """The control task's ``scontrol show job`` fields; cached once read."""
        if self._job_fields is None:
            fields = self._show_control_job(errors)
            if fields:
                self._job_fields = fields
            return fields
        return self._job_fields

    def _show_control_job(self, errors: List[str]) -> Dict[str, str]:
        job = f"{self.array_job_id}_{self.control_task}"
        rc, out, err = self._run(["scontrol", "show", "job", "--oneliner", job])
        if rc != 0:
            errors.append(f"scontrol show job {job}: {err.strip()}")
            return {}
        return parse_scontrol_fields(out)

    def _read_throttle(self, errors: List[str]) -> Optional[int]:
        # Read fresh: it is what the CM checks.
        value = self._show_control_job(errors).get("ArrayTaskThrottle")
        throttle = _as_int(value, -1)
        return throttle if throttle >= 0 else None

    def _alive_tasks(self, errors: List[str]) -> Optional[set]:
        """Ids of the tasks that haven't ended, or None if squeue failed."""
        rows = self._squeue(errors)
        return None if rows is None else {row[0] for row in rows}

    def _squeue(self, errors: List[str]) -> Optional[List[List[str]]]:
        rc, out, err = self._run(
            [
                "squeue",
                f"--jobs={self.array_job_id}",
                "--array",
                "--noheader",
                "--format=%K|%T|%r|%S|%N",
            ]
        )
        if rc != 0:
            errors.append(f"squeue: {err.strip()}")
            return None
        rows = []
        for line in out.splitlines():
            if not line.strip():
                continue
            row = line.split("|")
            if len(row) != 5:
                errors.append(f"squeue: unexpected row {line!r}")
                continue
            rows.append([field.strip() for field in row])
        return rows

    def _observe(self, errors: List[str]) -> None:
        rows = self._squeue(errors)
        if rows is None:
            return  # keep the last good observation; observed_at tells its age
        now = self._clock()
        throttle = self._read_throttle(errors)
        # The throttle's free slots, which the lowest pending indices get. Slurm reports one
        # reason for all of them, the first limit that blocks, so the reason alone can't tell
        # which ones the throttle holds. Without a known throttle (0 means none), go by it.
        room = None
        if throttle:
            started = sum(1 for row in rows if row[1] not in _NOT_HOLDING_THROTTLE)
            room = max(0, throttle - started)
        tasks, throttled = [], 0
        for task_id, state, reason, start, nodelist in sorted(rows, key=_task_order):
            if state == "PENDING":
                held = reason == THROTTLE_REASON if room is None else room == 0
                if held:
                    throttled += 1
                    continue
                if room is not None:
                    room -= 1
            tasks.append(
                {
                    "id": task_id,
                    "state": state,
                    "reason": _slurm_reason(reason) if state == "PENDING" else None,
                    "start": parse_slurm_time(start) if state == "PENDING" else None,
                    "nodes": (
                        expand_hostlist(nodelist)
                        if nodelist and state != "PENDING" and nodelist != "(null)"
                        else []
                    ),
                }
            )
        job_nodes = {node for task in tasks for node in task["nodes"]}
        self._observed = {
            "observed_at": now,
            "throttle": throttle,
            "tasks": tasks,
            "throttled": throttled,
            "drained_nodes": sorted(job_nodes & self._drained_nodes(errors)),
        }

    def _drained_nodes(self, errors: List[str]) -> set:
        rc, out, err = self._run(
            ["sinfo", "--noheader", "--Node", "--states=drain,drained,draining", "--format=%N"]
        )
        if rc != 0:
            errors.append(f"sinfo: {err.strip()}")
            return set()
        return {line.strip() for line in out.splitlines() if line.strip()}


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _task_order(row: Sequence[str]) -> Tuple[int, str]:
    """Sort squeue rows by array index, as Slurm starts pending tasks."""
    task_id = row[0]
    return (int(task_id), "") if task_id.isdigit() else (sys.maxsize, task_id)


def _slurm_reason(reason: str) -> Optional[str]:
    """A pending reason, or None when Slurm reports none (e.g. right after an update)."""
    return None if reason in ("", "None", "(null)") else reason


# --- Supervising -----------------------------------------------------------------------------------


class Supervisor:
    """Runs the helper as a child process, and restarts it whenever it exits (``--supervise``).

    The wait before a restart starts at ``first_wait`` and doubles after each child that ran less
    than ``longest_wait``, up to ``longest_wait``. It never gives up: while the helper is down, the
    job only can't grow or release nodes. ``stop()`` (on SIGTERM or SIGINT) ends the child and
    returns from ``run()`` without a restart.
    """

    def __init__(
        self,
        command: Sequence[str],
        first_wait: float = SUPERVISE_FIRST_WAIT,
        longest_wait: float = SUPERVISE_LONGEST_WAIT,
    ) -> None:
        self._command = list(command)
        self._first_wait = first_wait
        self._longest_wait = longest_wait
        self._stopping = False
        self._child: Optional[subprocess.Popen] = None
        self.restarts = 0

    def stop(self) -> None:
        """End the child and don't restart it. Safe to call from a signal handler."""
        self._stopping = True
        child = self._child
        if child is not None:
            try:
                child.terminate()
            except OSError:  # it has exited already
                pass

    def run(self) -> int:
        wait = self._first_wait
        while not self._stopping:
            started = time.monotonic()
            self._child = subprocess.Popen(self._command)  # nosec B603 - this script, no shell
            if self._stopping:  # stop() came before the child existed
                self._child.terminate()
            code = self._child.wait()
            if self._stopping:
                break
            if time.monotonic() - started >= self._longest_wait:
                wait = self._first_wait
            log(f"the helper exited with {code}; restarting it in {wait:g}s")
            self._sleep(wait)
            wait = min(wait * 2, self._longest_wait)
            if not self._stopping:
                self.restarts += 1
                log(f"restarting the helper (restart {self.restarts})")
        log("supervisor stopped")
        return 0

    def _sleep(self, seconds: float) -> None:
        """Sleep, but return soon after stop()."""
        end = time.monotonic() + seconds
        while not self._stopping:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 1.0))


# --- Command line ----------------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    # No abbreviations: --supervise is found by its exact name to build the child's arguments.
    parser = argparse.ArgumentParser(
        description="Run the Slurm commands the Slurm CM asks for.", allow_abbrev=False
    )
    parser.add_argument("--dir", required=True, help="directory of desired.json / observed.json")
    parser.add_argument("--array-job-id", required=True, help="SLURM_ARRAY_JOB_ID")
    parser.add_argument(
        "--control-task", default="0", help="the array task that hosts the control processes"
    )
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help="seconds")
    parser.add_argument(
        "--probe-arg",
        action="append",
        default=[],
        help="extra sbatch --test-only option, e.g. --probe-arg=--segment=16; repeatable",
    )
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    parser.add_argument(
        "--supervise",
        action="store_true",
        help="run the helper as a child process, and restart it whenever it exits",
    )
    # Set by the supervisor on its child.
    parser.add_argument("--parent-pid", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.supervise and args.once:
        parser.error("--supervise and --once can't be used together")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.supervise:
        interpreter = [sys.executable, "-I"] if sys.flags.isolated else [sys.executable]
        child_args = [arg for arg in argv if arg != "--supervise"]
        supervisor = Supervisor(
            interpreter + [os.path.abspath(__file__)] + child_args + [f"--parent-pid={os.getpid()}"]
        )
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda signum, frame: supervisor.stop())
        log(f"supervising the helper for array job {args.array_job_id}")
        return supervisor.run()
    os.makedirs(args.dir, exist_ok=True)
    helper = SlurmHelper(args.dir, args.array_job_id, args.control_task, args.probe_arg)
    if args.once:
        helper.poll()
        return 0
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
    helper.serve(args.interval, args.parent_pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
