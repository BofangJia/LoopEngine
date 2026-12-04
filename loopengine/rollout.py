from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
from typing import Callable
import zlib

Command = tuple[list[str], dict[str, str]]


@dataclasses.dataclass(frozen=True)
class Processes:

    worker: Callable[[int, str, Path, Path], Command]
    workers_per_gpu: int
    server: Callable[[int, Path], Command] | None = None
    render_error: re.Pattern | None = None
    stall_seconds: float = 900.0
    max_attempts: int = 3


def stamp() -> str:

    now = time.time()
    return time.strftime("%m-%d %H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1e6):06d}"


STAMP_WIDTH = len(stamp())


def log(message: str) -> None:
    print(stamp(), f"[rollout] {message}", flush=True)


def claim_path(job_file: Path) -> Path:
    return job_file.with_name(job_file.name.removesuffix(".job.json") + ".claim")


def claim(jobs_dir: Path, worker_id: str) -> dict | None:

    for job_file in sorted(jobs_dir.glob("*.job.json")):
        job = json.loads(job_file.read_text())
        if Path(job["output"]).is_file():
            continue
        try:
            descriptor = os.open(claim_path(job_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(descriptor, worker_id.encode())
        os.close(descriptor)
        return {**job, "_claim": str(claim_path(job_file))}
    return None


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(value))
    os.replace(partial, path)


class JobSpans:

    def __init__(self, logs_dir: Path, render_error: re.Pattern | None) -> None:
        self.logs_dir, self.render_error = logs_dir, render_error
        self.offsets: dict[Path, int] = {}
        self.partial: dict[Path, str] = {}
        self.open: dict[Path, tuple[str, str] | None] = {}
        self.latest: dict[str, str] = {}
        self.ended: set[str] = set()
        self.tainted: set[str] = set()

    def read(self) -> None:
        for path in sorted(self.logs_dir.glob("worker_*.log")):
            with open(path, "rb") as stream:
                stream.seek(self.offsets.get(path, 0))
                data = stream.read()
            self.offsets[path] = self.offsets.get(path, 0) + len(data)
            lines = (self.partial.get(path, "") + data.decode(errors="replace")).split("\n")
            self.partial[path] = lines.pop()
            for line in lines:
                self._line(path, line)

    def unfinished(self, job_id: str) -> bool:
        return job_id in self.latest and job_id not in self.ended

    def _line(self, path: Path, line: str) -> None:
        for marker in (" JOB_START ", " JOB_END ", " JOB_ERROR "):
            if marker in line:
                head, job_id = line.split(marker, 1)
                job_id = job_id.strip()
                if marker == " JOB_START ":
                    started = head[-STAMP_WIDTH:]
                    self.open[path] = (job_id, started)
                    if started >= self.latest.get(job_id, ""):
                        self.latest[job_id] = started
                        self.ended.discard(job_id)
                        self.tainted.discard(job_id)
                else:
                    if marker == " JOB_END " and self.open.get(path) == (job_id, self.latest.get(job_id)):
                        self.ended.add(job_id)
                    self.open[path] = None
                return
        span = self.open.get(path)
        if span and span[1] == self.latest.get(span[0]) and self.render_error and self.render_error.search(line):
            self.tainted.add(span[0])


def gpu_local_cpus(gpus: list[int]) -> dict[int, str]:

    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"], text=True)
    allowed, result = os.sched_getaffinity(0), {}
    for row in rows.splitlines():
        gpu, bus = (part.strip() for part in row.split(","))
        if int(gpu) not in gpus:
            continue
        domain, address = bus.split(":", 1)
        local = (Path("/sys/bus/pci/devices") / f"{int(domain, 16):04x}:{address.lower()}" / "local_cpulist").read_text()
        cpus = set()
        for part in local.strip().split(","):
            bounds = [int(value) for value in part.split("-")]
            cpus.update(range(bounds[0], bounds[-1] + 1))
        result[int(gpu)] = ",".join(map(str, sorted(cpus & allowed)))
    assert set(result) == set(gpus) and all(result.values()), f"no local CPUs for some of GPUs {gpus}"
    return result


def run_jobs(
    jobs: list[dict],
    processes: Processes,
    *,
    work_dir: str | Path,
    gpus: list[int],
    on_done: Callable[[dict, dict], None] | None = None,
    poll_seconds: float = 10.0,
) -> dict[str, dict]:

    work = Path(work_dir).resolve()
    sockets = Path(tempfile.gettempdir()) / f"loopengine-{zlib.crc32(str(work).encode()):08x}"
    jobs_dir, logs_dir = work / "jobs", work / "logs"
    for directory in (jobs_dir, logs_dir, sockets):
        directory.mkdir(parents=True, exist_ok=True)
    queue: dict[str, tuple[dict, Path]] = {}
    for job in jobs:
        assert job["id"] not in queue, f"duplicate job id {job['id']}"
        job_file = jobs_dir / f"{len(queue):06d}.job.json"
        job_file.write_text(json.dumps(job))
        claim_path(job_file).unlink(missing_ok=True)
        queue[job["id"]] = (job, claim_path(job_file))
    output_dirs = sorted({str(Path(job["output"]).parent) for job in jobs})
    results: dict[str, dict] = {}
    attempts = dict.fromkeys(queue, 0)
    spans = JobSpans(logs_dir, processes.render_error)

    def collect() -> None:
        spans.read()
        existing = {os.path.join(d, name) for d in output_dirs if os.path.isdir(d) for name in os.listdir(d)}
        for job_id, (job, job_claim) in queue.items():
            if job_id in results or job["output"] not in existing:
                continue
            if spans.unfinished(job_id):
                continue
            if job_id in spans.tainted:
                log(f"rendering error during {job_id}; rerunning it")
                for path in (job["output"], job.get("replay")):
                    if path:
                        Path(path).unlink(missing_ok=True)
                job_claim.unlink(missing_ok=True)
                spans.tainted.discard(job_id)
                continue
            results[job_id] = json.loads(Path(job["output"]).read_text())
            if on_done is not None:
                on_done(job, results[job_id])

    collect()
    if len(results) == len(queue):
        return results

    cpus = gpu_local_cpus(gpus)
    socket = {gpu: sockets / f"policy_g{gpu}.sock" for gpu in gpus}
    servers: list[subprocess.Popen] = []
    slots: dict[tuple[int, int], subprocess.Popen | None] = {(g, i): None for g in gpus for i in range(processes.workers_per_gpu)}
    started: dict[tuple[int, int], float] = {}

    def start(command: Command, gpu: int, log_name: str) -> subprocess.Popen:
        cmd, env = command
        return subprocess.Popen(["taskset", "--cpu-list", cpus[gpu], *cmd], env=env, stdout=open(logs_dir / log_name, "a"),
                                stderr=subprocess.STDOUT, start_new_session=True)

    def fail(job_id: str, why: str) -> None:
        attempts[job_id] += 1
        log(f"{job_id} failed ({why}), attempt {attempts[job_id]}")
        assert attempts[job_id] < processes.max_attempts, f"job {job_id} failed {attempts[job_id]} times; see {logs_dir}"

    try:
        if processes.server is not None:
            for gpu in gpus:
                Path(f"{socket[gpu]}.ready").unlink(missing_ok=True)
                servers.append(start(processes.server(gpu, socket[gpu]), gpu, f"server_g{gpu}.log"))
            while not all(Path(f"{socket[gpu]}.ready").is_file() for gpu in gpus):
                assert all(s.poll() is None for s in servers), f"a policy server exited; see {logs_dir}/server_g*.log"
                time.sleep(5)
        log(f"{len(queue) - len(results)} jobs on GPUs {gpus}, {processes.workers_per_gpu} workers each")
        while len(results) < len(queue):
            collect()
            assert all(s.poll() is None for s in servers), f"a policy server exited; see {logs_dir}/server_g*.log"
            for (gpu, index), proc in slots.items():
                if proc is None:
                    continue
                worker_id = f"g{gpu}w{index}"
                worker_log = logs_dir / f"worker_{worker_id}.log"
                if proc.poll() is None:
                    if time.time() - max(started[gpu, index], worker_log.stat().st_mtime) > processes.stall_seconds:
                        log(f"worker {worker_id} is silent; killing it")
                        os.killpg(proc.pid, signal.SIGKILL)
                    continue
                if proc.returncode == 4:
                    fail(re.findall(r"JOB_ERROR (\S+)", worker_log.read_text(errors="replace"))[-1], "exception")
                elif proc.returncode not in (0, 3):
                    for job_id, (_, job_claim) in queue.items():
                        if job_id not in results and job_claim.exists() and job_claim.read_text() == worker_id:
                            job_claim.unlink()
                            fail(job_id, f"worker {worker_id} exited with {proc.returncode}")
                slots[gpu, index] = None
            claimed = {name for name in os.listdir(jobs_dir) if name.endswith(".claim")}
            if any(job_id not in results and job_claim.name not in claimed for job_id, (_, job_claim) in queue.items()):
                for (gpu, index), proc in slots.items():
                    if proc is None:
                        worker_id = f"g{gpu}w{index}"
                        started[gpu, index] = time.time()
                        slots[gpu, index] = start(processes.worker(gpu, worker_id, jobs_dir, socket[gpu]), gpu,
                                                  f"worker_{worker_id}.log")
            time.sleep(poll_seconds)
        return results
    finally:
        live = [proc for proc in [*slots.values(), *servers] if proc is not None and proc.poll() is None]
        for proc in live:
            os.killpg(proc.pid, signal.SIGTERM)
        for proc in live:
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
