"""Execution-buffer identity and portable acceleration configuration checks."""

import unittest
from dataclasses import dataclass, replace

import torch

from wall_x.inference.cerebellum.acceleration import copy_inputs, signature, tree_map
from wall_x.inference.cerebellum.config import WallXEngineConfig


@dataclass
class Layout:
    permutation: torch.Tensor
    segments: tuple


class AccelerationTests(unittest.TestCase):
    def test_new_observation_refreshes_every_buffer_without_aliasing(self):
        request = {
            "image": torch.ones(2, 3),
            "layout": Layout(torch.arange(3), ((0, 2), (2, 3))),
            "noise": [torch.zeros(4)],
        }
        static = tree_map(lambda t: t.detach().clone(), request)
        request["image"].mul_(3)
        request["layout"].permutation[:] = torch.tensor([2, 0, 1])
        request["noise"][0].add_(7)
        self.assertEqual(static["image"].sum().item(), 6)
        self.assertEqual(signature(request), signature(static))
        copy_inputs(static, request)
        torch.testing.assert_close(static["image"], request["image"])
        torch.testing.assert_close(
            static["layout"].permutation, request["layout"].permutation
        )
        torch.testing.assert_close(static["noise"][0], request["noise"][0])
        request["image"].zero_()
        self.assertEqual(static["image"].sum().item(), 18)

    def test_bucket_key_distinguishes_shape_dtype_stride_and_scalar_layout(self):
        x = torch.ones(2, 3)
        for y in (torch.ones(3, 2), x.double(), torch.ones(3, 2).T):
            self.assertNotEqual(signature(x), signature(y))
        self.assertNotEqual(
            signature(Layout(x, ((0, 2),))), signature(Layout(x, ((0, 3),)))
        )

    def test_acceleration_does_not_change_golden_semantics(self):
        config = WallXEngineConfig(
            checkpoint_dir="/model", norm_key="x2_normal", robot_id="10070"
        )
        for mode in ("prepared", "cuda_graph"):
            self.assertEqual(
                config.semantic_config(),
                replace(config, compile_mode=mode).semantic_config(),
            )
        self.assertNotEqual(
            config.semantic_config(),
            replace(config, num_inference_timesteps=20).semantic_config(),
        )
        with self.assertRaises(ValueError):
            replace(config, max_graph_buckets=1)


if __name__ == "__main__":
    unittest.main()
