import asyncio
import unittest
from types import SimpleNamespace

import msgpack
import msgpack_numpy
import numpy as np

from wall_x.serving.cerebellum_client import (
    CerebellumDesktopClient,
    ControlHistory,
    DesktopTrajectory,
    desktop_row26,
    serialized_contract,
)


def state(x=0.0):
    return {
        "follow1_pos": [x, 2, 3, 0, 0, np.pi / 2, 0.2],
        "follow2_pos": [x, 5, 6, 0, 0, 0, 0.3],
    }


def response():
    return {
        "follow1_pos": np.tile(state()["follow1_pos"], (32, 1)).tolist(),
        "follow2_pos": np.tile(state()["follow2_pos"], (32, 1)).tolist(),
        "model_valid_rows": 31,
        "cerebellum_protocol": {
            "version": 1,
            "robot_type": "desktop",
            "representation": "absolute_euler_zyx",
            "serialized_rows": 32,
            "state_anchor_rows": 1,
            "model_valid_rows": 31,
        },
    }


class HistoryTests(unittest.TestCase):
    def test_coordinates_grippers_and_copies(self):
        original = state()
        row = desktop_row26(original)
        np.testing.assert_allclose(row[3:9], [0, -1, 0, 1, 0, 0], atol=1e-7)
        np.testing.assert_allclose(row[[9, 19]], [0.2, 0.3])
        self.assertTrue(np.all(row[20:] == 0))
        cache = ControlHistory()
        for i in range(4):
            cache.record(i * 0.05, state(i), state(10 + i), acknowledged=True)
        hist = cache.snapshot(0.2)
        np.testing.assert_array_equal(hist["hist_follow"][:, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(hist["hist_cmd"][:, 0], [10, 11, 12, 13])
        hist["hist_cmd"][:] = 999
        self.assertLess(cache.snapshot(0.2)["hist_cmd"].max(), 999)

    def test_ack_cold_gap_stale_future_and_reset(self):
        cache = ControlHistory()
        for i in range(4):
            cache.record(i * 0.05, state(i), state(i), acknowledged=False)
        self.assertEqual(cache.snapshot(0.2), {})
        for i in range(4):
            cache.record(i * 0.05, state(i), state(i), acknowledged=True)
        self.assertEqual(cache.snapshot(0.15), {})  # Never include current/future rows.
        self.assertEqual(cache.snapshot(0.5), {})
        self.assertEqual(len(cache.snapshot(0.2)["hist_follow"]), 4)
        cache.record(0.5, state(), state(), acknowledged=True)
        self.assertEqual(cache.snapshot(0.55), {})
        for i in range(1, 4):
            cache.record(0.5 + i * 0.05, state(), state(), acknowledged=True)
        self.assertEqual(len(cache.snapshot(0.7)["hist_follow"]), 4)
        with self.assertRaises(ValueError):
            cache.record(0.6, state(), state(), acknowledged=True)
        self.assertEqual(cache.snapshot(0.7), {})
        cache.reset()
        self.assertEqual(cache.snapshot(0.7), {})

    def test_anchor_trim_and_malformed_response(self):
        out = response()
        out["follow1_pos"][0][0] = -99
        trajectory = DesktopTrajectory.from_response(out)
        self.assertEqual(trajectory.command_at(0)["follow1_pos"][0], 0)
        with self.assertRaises(IndexError):
            trajectory.command_at(31)
        cfg = SimpleNamespace(
            robot_type="desktop",
            robot_use_joint_angle_control=False,
            robot_action_start_ratio=0.25,
        )
        out["follow1_pos"] = out["follow1_pos"][8:]
        out["follow2_pos"] = out["follow2_pos"][8:]
        out["cerebellum_protocol"] = serialized_contract(cfg, out, 31)
        self.assertEqual(DesktopTrajectory.from_response(out).anchor_rows, 0)
        out["follow1_pos"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            DesktopTrajectory.from_response(out)
        with self.assertRaises(ValueError):
            DesktopTrajectory.from_response({"predict_action": np.ones((1, 32, 26))})


class FakeSocket:
    def __init__(self, delay=0):
        self.delay, self.closed = delay, False
        self.requests = []

    async def send(self, packed):
        self.requests.append(
            msgpack.unpackb(packed, raw=False, object_hook=msgpack_numpy.decode)
        )

    async def recv(self):
        await asyncio.sleep(self.delay)
        return msgpack.packb(response(), use_bin_type=True)

    async def close(self):
        self.closed = True


class ClientTests(unittest.IsolatedAsyncioTestCase):
    def client(self, delay=0, timeout=1):
        client = CerebellumDesktopClient("ws://127.0.0.1:43806", timeout_s=timeout)
        client._ws = FakeSocket(delay)
        return client

    async def infer(self, client, timestamp=0.2, instruction="task"):
        return await client.infer(
            timestamp=timestamp,
            state=state(),
            views={
                k: np.zeros((8, 8, 3), np.uint8)
                for k in ("camera_front", "camera_left", "camera_right")
            },
            instruction=instruction,
        )

    def fill(self, client):
        for i in range(4):
            client.record_control_tick(
                i * 0.05, state(i), state(i + 10), acknowledged=True
            )

    async def test_prediction_does_not_acknowledge_commands(self):
        client = self.client()
        self.fill(client)
        await self.infer(client)
        np.testing.assert_array_equal(
            client.history.snapshot(0.2)["hist_cmd"][:, 0], [10, 11, 12, 13]
        )
        self.assertEqual(client.last_request_history_length, 4)
        await self.infer(client, timestamp=0.25, instruction="new task")
        self.assertEqual(client.last_request_history_length, 0)
        client.reset()
        await self.infer(client, timestamp=0)
        self.assertEqual(client.last_request_history_length, 0)

    async def test_timeout_closes_socket_and_discards_history(self):
        client = self.client(delay=0.2, timeout=0.01)
        socket = client._ws
        self.fill(client)
        with self.assertRaises(asyncio.TimeoutError):
            await self.infer(client)
        self.assertTrue(socket.closed)
        self.assertIsNone(client._ws)
        self.assertEqual(client.history.snapshot(0.2), {})
        with self.assertRaises(RuntimeError):
            await self.infer(client)

    async def test_reset_during_request_discards_stale_reply(self):
        client = self.client(delay=0.03)
        task = asyncio.create_task(self.infer(client))
        await asyncio.sleep(0.01)
        client.reset()
        with self.assertRaisesRegex(RuntimeError, "response discarded"):
            await task
        self.assertIsNone(client._ws)


if __name__ == "__main__":
    unittest.main()
