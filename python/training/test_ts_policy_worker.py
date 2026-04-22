from __future__ import annotations

import json
import queue
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.ts_policy_worker import TsPolicyWorker


class TsPolicyWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_path = (
            Path(__file__).resolve().parents[2] / "fixtures" / "strategy_input" / "base_case.json"
        )
        cls.fixture_payload = json.loads(cls.fixture_path.read_text(encoding="utf-8"))

    def test_worker_handles_multiple_sequential_requests_without_restart(self) -> None:
        worker = TsPolicyWorker(timeout_seconds=5.0)
        try:
            first = worker.request(
                strategy_name="static",
                fixture_payload=self.fixture_payload,
                variant="equal",
            )
            pid = worker.pid
            second = worker.request(
                strategy_name="ruleBased",
                fixture_payload=self.fixture_payload,
                variant="apyTvl",
            )

            self.assertIsNotNone(pid)
            self.assertEqual(worker.pid, pid)
            self.assertIn("targetWeightsBips", first)
            self.assertIn("targetWeightsBips", second)
        finally:
            worker.close()

    def test_parse_invalid_json_response_raises_clear_error(self) -> None:
        worker = TsPolicyWorker()
        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            worker._parse_response_line("not-json")

    def test_parse_error_payload_raises_clear_error(self) -> None:
        worker = TsPolicyWorker()
        with self.assertRaisesRegex(RuntimeError, "returned error"):
            worker._parse_response_line(json.dumps({"ok": False, "error": "boom"}))

    def test_request_timeout_raises_clear_error(self) -> None:
        worker = TsPolicyWorker(timeout_seconds=0.01)
        fake_process = MagicMock()
        fake_process.poll.return_value = None
        fake_process.stdin.write.return_value = None
        fake_process.stdin.flush.return_value = None
        worker._process = fake_process
        worker._response_lines = queue.Queue()
        worker.close = MagicMock()
        worker.start = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "timed out"):
            worker.request(
                strategy_name="static",
                fixture_payload=self.fixture_payload,
                variant="equal",
                timeout_seconds=0.01,
            )

    def test_unexpected_worker_exit_raises_clear_error(self) -> None:
        worker = TsPolicyWorker(timeout_seconds=0.01)
        fake_process = MagicMock()
        fake_process.poll.return_value = 1
        fake_process.returncode = 1
        fake_process.stdin.write.return_value = None
        fake_process.stdin.flush.return_value = None
        worker._process = fake_process
        worker._response_lines = queue.Queue()
        worker._stderr_lines.append("worker crashed")
        worker.close = MagicMock()
        worker.start = MagicMock()

        with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
            worker.request(
                strategy_name="static",
                fixture_payload=self.fixture_payload,
                variant="equal",
                timeout_seconds=0.1,
            )


if __name__ == "__main__":
    unittest.main()
