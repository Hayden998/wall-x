"""Verify observable startup and request lifecycle without loading a model."""

import asyncio
import contextlib
import logging
from pathlib import Path
import socket
import subprocess
import sys
import unittest

import websockets

from wall_x._vendor.harrix.serving.websocket_policy_server import (
    WebsocketPolicyServer,
    logger,
    msgpack,
)

ROOT = Path(__file__).resolve().parents[1]


class EchoPolicy:
    def infer(self, obs):
        if obs.get("fail"):
            raise ValueError("test inference failure")
        return {"actions": [1, 2, 3]}


def free_port():
    for port in range(43801, 43900):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No available test port in 43801-43899")


class ServingLoggingTests(unittest.IsolatedAsyncioTestCase):
    async def connect(self, port, task):
        async def wait_ready():
            while True:
                if task.done():
                    task.result()
                    raise AssertionError("Server exited before becoming ready")
                try:
                    return await websockets.connect(
                        f"ws://127.0.0.1:{port}", open_timeout=1
                    )
                except OSError:
                    await asyncio.sleep(0.01)

        return await asyncio.wait_for(wait_ready(), timeout=5)

    async def exercise(self, fail=False):
        port = free_port()
        server = WebsocketPolicyServer(
            EchoPolicy(), host="127.0.0.1", port=port, metadata={"test": True}
        )
        with self.assertLogs(logger, level=logging.INFO) as captured:
            task = asyncio.create_task(server.run())
            ws = None
            try:
                ws = await self.connect(port, task)
                self.assertEqual(msgpack.unpackb(await ws.recv()), {"test": True})
                if fail:
                    await ws.send(msgpack.packb({"fail": True}))
                    with self.assertRaises(websockets.ConnectionClosedError):
                        await asyncio.wait_for(ws.recv(), 2)
                    self.assertEqual(ws.close_code, 1011)
                else:
                    for _ in range(2):
                        await ws.send(
                            msgpack.packb({"instruction": "PRIVATE_INPUT_SENTINEL"})
                        )
                        response = msgpack.unpackb(await asyncio.wait_for(ws.recv(), 2))
                        self.assertEqual(response["actions"], [1, 2, 3])
                        self.assertGreaterEqual(
                            response["server_timing"]["infer_ms"], 0
                        )
            finally:
                if ws is not None:
                    await ws.close()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        return server, [record.getMessage() for record in captured.records]

    async def test_ready_connection_and_completed_requests_are_correlated(self):
        server, messages = await self.exercise()
        self.assertIn("Service ready:", messages[0])
        self.assertIn("Waiting for client connections", messages[0])
        connected = next(m for m in messages if m.startswith("Client connected"))
        connection_id = connected.split("connection_id=")[1].split()[0]
        lifecycle = [m for m in messages if "connection_id=" in m]
        self.assertTrue(all(f"connection_id={connection_id}" in m for m in lifecycle))
        started = [m for m in messages if m.startswith("Inference request started")]
        completed = [m for m in messages if m.startswith("Inference request completed")]
        self.assertEqual(len(started), 2)
        self.assertEqual(len(completed), 2)
        for index, (start, finish) in enumerate(zip(started, completed), 1):
            self.assertIn(f"request_id={index}", start)
            self.assertIn(f"request_id={index}", finish)
            self.assertIn("infer_ms=", finish)
            self.assertIn("total_ms=", finish)
        self.assertEqual(sum(m.startswith("Client disconnected") for m in messages), 1)
        self.assertNotIn("PRIVATE_INPUT_SENTINEL", "\n".join(messages))
        self.assertEqual(server._total_requests, 2)
        self.assertEqual(server._active_connections, 0)
        self.assertEqual(server._in_flight, 0)

    async def test_failed_inference_logs_failure_and_disconnect(self):
        server, messages = await self.exercise(fail=True)
        self.assertTrue(
            any(
                "Inference request failed" in m
                and "request_id=1" in m
                and "elapsed_ms=" in m
                for m in messages
            )
        )
        self.assertFalse(any("Inference request completed" in m for m in messages))
        self.assertEqual(sum(m.startswith("Client disconnected") for m in messages), 1)
        self.assertEqual(server._error_count, 1)
        self.assertEqual(server._active_connections, 0)
        self.assertEqual(server._in_flight, 0)

    async def test_bind_failure_never_announces_ready(self):
        with socket.socket() as sock:
            port = free_port()
            sock.bind(("127.0.0.1", port))
            sock.listen()
            server = WebsocketPolicyServer(EchoPolicy(), host="127.0.0.1", port=port)
            with self.assertNoLogs(logger, level=logging.INFO):
                with self.assertRaises(OSError):
                    await server.run()


class StartupLoggingTests(unittest.TestCase):
    def test_unified_cli_enables_info_even_after_warning_handler_exists(self):
        code = """
import logging, sys
from unittest.mock import patch
from scripts import cerebellum_inference as cli
logging.basicConfig(level=logging.WARNING)
def fake_run(args):
    logging.getLogger("wall_x._vendor.harrix.serving.websocket_policy_server").info(
        "VISIBLE_READY_MARKER")
with patch.object(cli, "run", fake_run):
    sys.argv = ["cerebellum_inference", "serve", "--config", "unused.json"]
    cli.main()
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("INFO", result.stderr)
        self.assertIn("VISIBLE_READY_MARKER", result.stderr)


if __name__ == "__main__":
    unittest.main()
