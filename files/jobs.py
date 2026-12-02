"""Run one model job at a time in the lab's own Python process."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock, Timer
from time import monotonic
from uuid import UUID


MAX_UPLOAD_BYTES = 100 * 1024 * 1024
WORK_TIMEOUT = 15 * 60
RETENTION = 60 * 60
MAX_ACTIVE_JOBS = 6
ACTIVE = {"queued", "running"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Lab:
    number: int
    sample: str
    extensions: tuple[str, ...]


LABS = {
    "image": Lab(1, "Multimedia_Lab1/data/coil-100/obj1__5.png", (".jpg", ".jpeg", ".png")),
    "video": Lab(2, "Multimedia_Lab2/data/clips/queries/Q01.mp4", (".mp4", ".mov", ".m4v", ".webm")),
    "summary": Lab(3, "Multimedia_Lab3/resources/tvsum/AwmHb44_ouw.mp4", (".mp4",)),
}


class SubmissionError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    id: UUID
    module: str
    directory: Path
    source: Path
    created: float
    state: str = "queued"
    message: str = "Waiting for the model worker."
    process: subprocess.Popen | None = None
    result: dict | None = None


class JobManager:
    def __init__(self, root, logger):
        self.root = root
        self.web = root / "files"
        self.logger = logger
        config = self.web / "local_settings.json"
        self.settings = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        self.storage = TemporaryDirectory(prefix="multimedia-lab-", ignore_cleanup_errors=True)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
        self.lock = Lock()
        self.jobs = {}
        self.cancelled = {}
        self.pending_cleanup = set()

    def submit(self, job_id, module, use_sample, upload):
        lab = LABS.get(module)
        if not lab or use_sample == (upload is not None):
            raise SubmissionError("Choose one sample or upload one file.")
        if use_sample:
            source = self.root / lab.sample
            if not source.is_file():
                raise SubmissionError("The sample is missing. Check the lab resources listed in README.md.", 503)
        else:
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in lab.extensions:
                formats = ", ".join(ext[1:].upper() for ext in lab.extensions)
                raise SubmissionError(f"Choose a file in one of these formats: {formats}.")

        directory = Path(mkdtemp(dir=self.storage.name))
        try:
            if not use_sample:
                source = directory / f"upload{suffix}"
                upload.save(source)
                size = source.stat().st_size
                if size == 0:
                    raise SubmissionError("This file is empty. Choose another file.")
                if size > MAX_UPLOAD_BYTES:
                    raise SubmissionError("Choose a file no larger than 100 MB.", 413)
            job = Job(job_id, module, directory, source, monotonic())
            with self.lock:
                self._prune()
                if job_id in self.cancelled:
                    raise SubmissionError("This run was cancelled.", 409)
                if job_id in self.jobs:
                    raise SubmissionError("A run with this ID already exists.", 409)
                if sum(current.state in ACTIVE for current in self.jobs.values()) >= MAX_ACTIVE_JOBS:
                    raise SubmissionError("The model queue is full. Try again after a run finishes.", 429)
                self.jobs[job_id] = job
                self.pool.submit(self._run, job)
            return job
        except Exception:
            self._discard(directory)
            raise

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def snapshot(self, job):
        with self.lock:
            return {"state": job.state, "message": job.message, "result": job.result}

    def media(self, job_id, name):
        if Path(name).name != name or Path(name).suffix.lower() not in {".png", ".jpg", ".mp4", ".webm"}:
            return None
        with self.lock:
            job = self.jobs.get(job_id)
            if job and job.state == "completed":
                return job.directory / name
        return None

    def cancel(self, job_id):
        with self.lock:
            self.cancelled[job_id] = monotonic()
            job = self.jobs.pop(job_id, None)
            if job is None:
                return
            job.state = "cancelled"
            job.message = "Run cleared."
            process = job.process
        if process is None:
            self._discard(job.directory)
        else:
            self._stop(process)

    def close(self):
        with self.lock:
            job_ids = list(self.jobs)
        for job_id in job_ids:
            self.cancel(job_id)
        self.pool.shutdown(wait=True)
        self.storage.cleanup()

    def _prune(self):
        # Call while holding the lock. Expire finished runs and retry deletes
        # that Windows deferred while a browser held an open media stream.
        cutoff = monotonic() - RETENTION
        self.cancelled = {key: time for key, time in self.cancelled.items() if time > cutoff}
        for job_id, job in list(self.jobs.items()):
            if job.state not in ACTIVE and job.created < cutoff:
                del self.jobs[job_id]
                self.pending_cleanup.add(job.directory)
        for directory in list(self.pending_cleanup):
            shutil.rmtree(directory, ignore_errors=True)
            if not directory.exists():
                self.pending_cleanup.remove(directory)

    def _discard(self, directory):
        shutil.rmtree(directory, ignore_errors=True)
        if directory.exists():
            with self.lock:
                self.pending_cleanup.add(directory)

    def _configured_path(self, key):
        value = os.environ.get(key) or self.settings.get(key)
        return (self.root / value).resolve() if value else None

    def _command(self, job):
        lab = LABS[job.module].number
        key = f"LAB{lab}_PYTHON"
        python = os.environ.get(key)
        if python is None:
            executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
            candidates = (
                self.web / f".venv-lab{lab}" / executable,
                self.root / f"Multimedia_Lab{lab}" / ".venv" / executable,
                self._configured_path(key),
            )
            python = next((path for path in candidates if path and path.is_file()), None)
        if python is None or not (self.root / python).is_file():
            raise SubmissionError(f"Lab {lab} needs its Python environment. See README.md for setup.", 503)

        worker = self.web / "worker.py"
        # The legacy embeddable interpreter omits the script directory from sys.path.
        bootstrap = "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')"
        command = [str((self.root / python).resolve()), "-B", "-u", "-c", bootstrap, str(worker),
                   job.module, str(job.source), str(job.directory)]
        if job.module in {"video", "summary"}:
            setting = "LAB2_FFMPEG" if job.module == "video" else "LAB3_FFMPEG"
            ffmpeg = self._configured_path(setting)
            if ffmpeg and (ffmpeg.is_file() or setting in os.environ):
                command.append(str(ffmpeg))
        return command

    @staticmethod
    def _stop(process):
        if process.poll() is not None:
            return
        if os.name == "nt":
            windows = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
            taskkill = Path(windows) / "System32" / "taskkill.exe" if windows else "taskkill.exe"
            try:
                subprocess.run([str(taskkill), "/pid", str(process.pid), "/t", "/f"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=NO_WINDOW, timeout=10, check=True)
                return
            except (OSError, subprocess.SubprocessError):
                pass
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def _run(self, job):
        process = None
        timeout = None
        messages = deque(maxlen=20)
        error = "The model could not finish. Check the PowerShell output for details."
        result = None
        try:
            with self.lock:
                if job.state == "cancelled":
                    return
                job.state = "running"
                job.message = "Starting the lab’s Python environment."
                environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
                environment.pop("PYTHONPATH", None)
                environment.pop("PYTHONHOME", None)
                process = subprocess.Popen(
                    self._command(job), cwd=job.directory, env=environment,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                )
                job.process = process
            timeout = Timer(WORK_TIMEOUT, self._stop, args=(process,))
            timeout.daemon = True
            timeout.start()
            started = monotonic()
            with process.stdout:
                for line in process.stdout:
                    line = line.strip()
                    if line.startswith("WEB_STATUS "):
                        with self.lock:
                            if job.state == "running":
                                job.message = line[11:]
                    elif line.startswith("WEB_ERROR "):
                        error = line[10:]
                    elif line:
                        messages.append(line)
            if process.wait() == 0:
                result = json.loads((job.directory / "result.json").read_text(encoding="utf-8"))
            elif monotonic() - started >= WORK_TIMEOUT:
                error = "The model reached its time limit. Try a shorter input or use the sample."
        except SubmissionError as issue:
            error = str(issue)
        except (OSError, ValueError) as issue:
            messages.append(str(issue))
        finally:
            if timeout is not None:
                timeout.cancel()
            if process is not None and process.poll() is None:
                self._stop(process)
                process.wait()
            with self.lock:
                job.process = None
                cancelled = job.state == "cancelled"
                if not cancelled:
                    job.result = result
                    job.state = "completed" if result is not None else "failed"
                    job.message = "Processing complete." if result is not None else error
            if result is None or cancelled:
                self._discard(job.directory)
            if result is None and not cancelled and messages:
                self.logger.warning("%s job %s failed\n%s", job.module, job.id, "\n".join(messages))
