from __future__ import annotations

"""Persistent TS policy worker transport for cross-language evaluation."""

import json
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
TS_WORKER_PATH = (
    REPO_ROOT
    / "apps"
    / "client"
    / "src"
    / "strategies"
    / "fixtures"
    / "runCanonicalStrategyWorker.ts"
)


class TsPolicyWorker:
    def __init__(
        self,
        *,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._response_lines: queue.Queue[str] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=100)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def pid(self) -> int | None:
        if self._process is None:
            return None
        return self._process.pid

    def start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return

        self._response_lines = queue.Queue()
        self._stderr_lines = deque(maxlen=100)
        self._process = subprocess.Popen(
            [
                "node",
                "--import",
                "tsx",
                str(TS_WORKER_PATH),
            ],
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(
            target=self._pump_stream_to_queue,
            args=(self._require_process().stdout, self._response_lines),
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stream_to_deque,
            args=(self._require_process().stderr, self._stderr_lines),
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def close(self) -> None:
        process = self._process
        self._process = None
        stdout_thread = self._stdout_thread
        stderr_thread = self._stderr_thread
        self._stdout_thread = None
        self._stderr_thread = None
        if process is None:
            return

        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)

        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
        if stdout_thread is not None:
            stdout_thread.join(timeout=0.2)
        if stderr_thread is not None:
            stderr_thread.join(timeout=0.2)

    def restart(self) -> None:
        self.close()
        self.start()

    def request(
        self,
        *,
        strategy_name: str,
        fixture_payload: Mapping[str, Any],
        variant: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.start()
            process = self._require_process()
            effective_timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds

            if process.stdin is None:
                raise RuntimeError("TS policy worker stdin is unavailable")

            request_payload = {
                "strategyName": strategy_name,
                "variant": variant,
                "fixturePayload": fixture_payload,
            }
            process.stdin.write(f"{json.dumps(request_payload)}\n")
            process.stdin.flush()

            raw_response = self._read_response_line(timeout_seconds=effective_timeout)
            return self._parse_response_line(raw_response)

    def _read_response_line(self, *, timeout_seconds: float) -> str:
        deadline = time.monotonic() + timeout_seconds
        process = self._require_process()

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise RuntimeError(
                    f"TS policy worker timed out after {timeout_seconds:.1f}s"
                )

            if process.poll() is not None and self._response_lines.empty():
                stderr_tail = "\n".join(self._stderr_lines)
                self.close()
                raise RuntimeError(
                    "TS policy worker exited unexpectedly"
                    f" with code {process.returncode}.\n"
                    f"stderr:\n{stderr_tail}"
                )

            try:
                return self._response_lines.get(timeout=min(0.1, remaining))
            except queue.Empty:
                continue

    def _parse_response_line(self, raw_line: str) -> dict[str, Any]:
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"TS policy worker returned invalid JSON: {raw_line}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError("TS policy worker response must be a JSON object")

        if payload.get("ok") is False:
            raise RuntimeError(
                f"TS policy worker returned error: {payload.get('error', 'unknown error')}"
            )

        result = payload.get("result")
        if payload.get("ok") is not True or not isinstance(result, dict):
            raise RuntimeError(f"TS policy worker returned malformed success payload: {payload}")
        return result

    def _require_process(self) -> subprocess.Popen[str]:
        if self._process is None:
            raise RuntimeError("TS policy worker is not running")
        return self._process

    @staticmethod
    def _pump_stream_to_queue(stream: Any, target_queue: queue.Queue[str]) -> None:
        try:
            for line in stream:
                target_queue.put(line.rstrip("\n"))
        finally:
            stream.close()

    @staticmethod
    def _pump_stream_to_deque(stream: Any, target_deque: deque[str]) -> None:
        try:
            for line in stream:
                target_deque.append(line.rstrip("\n"))
        finally:
            stream.close()

    def __enter__(self) -> "TsPolicyWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
