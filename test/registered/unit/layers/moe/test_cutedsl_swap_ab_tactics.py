"""Swap-AB CuTe-DSL MoE tactics whose FC1 gather leaves a producer warp idle."""

import importlib.util
import itertools
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (  # noqa: E402
    exclude_idle_gather_warp_swap_ab_tactics,
    swap_ab_tactic_has_idle_gather_warps,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# FlashInfer's swap-AB tactic space: (route_tile, gemm1, gemm2, k_steps).
ROUTE_TILES = (16, 32, 64, 128, 256)
GEMM_LAYOUTS = ((1, 1), (2, 1), (2, 2))  # (cta_group, channel_tiles)
# The excluded tactics: route tile 16, a 2-CTA FC1 (two layouts), any FC2 (three
# layouts), FC1 depth 4 (two FC2 depths).
NUM_TACTICS, NUM_EXCLUDED = 180, 12


def _gemm(route_tile, cta_group, channel_tiles):
    return ((128 * cta_group * channel_tiles, route_tile), (cta_group, 1), False)


def _all_tactics():
    return [
        (route_tile, _gemm(route_tile, *g1), _gemm(route_tile, *g2), k_steps)
        for route_tile in ROUTE_TILES
        for g1 in GEMM_LAYOUTS
        for g2 in GEMM_LAYOUTS
        for k_steps in itertools.product((4, 8), repeat=2)
    ]


def _expected(tactic) -> bool:
    route_tile, gemm1, _, k_steps = tactic[:4]
    return route_tile == 16 and gemm1[1][0] == 2 and k_steps[0] == 4


def _flashinfer_swap_ab_tuner():
    if importlib.util.find_spec("flashinfer") is None:
        return None
    try:
        from flashinfer.fused_moe.cute_dsl.blackwell import moe_swap_ab_tuner
    except ImportError:
        return None
    return moe_swap_ab_tuner


class TestSwapAbIdleGatherWarps(CustomTestCase):
    def test_only_2cta_fc1_at_route16_with_4_ksteps_is_excluded(self) -> None:
        # Four gather warps share (route_tile / cta_group / 4) * (k_steps / 4) tasks;
        # only a 2-CTA FC1 at route tile 16 and FC1 depth 4 leaves warps idle.
        tactics = _all_tactics()
        self.assertEqual(len(tactics), NUM_TACTICS)
        for tactic in tactics:
            with self.subTest(tactic=tactic):
                self.assertEqual(
                    swap_ab_tactic_has_idle_gather_warps(tactic), _expected(tactic)
                )
        excluded = [t for t in tactics if swap_ab_tactic_has_idle_gather_warps(t)]
        self.assertEqual(len(excluded), NUM_EXCLUDED)
        self.assertIn(
            (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4)),
            excluded,
        )

    def test_legacy_five_field_tactics(self) -> None:
        # Older FlashInfer releases carried a trailing scheduler flag.
        for tactic in _all_tactics():
            for use_clc in (False, True):
                legacy = (*tactic, use_clc)
                with self.subTest(tactic=legacy):
                    self.assertEqual(
                        swap_ab_tactic_has_idle_gather_warps(legacy),
                        _expected(tactic),
                    )

    def test_matches_installed_flashinfer(self) -> None:
        tuner = _flashinfer_swap_ab_tuner()
        if tuner is None:
            self.skipTest("FlashInfer swap-AB tuner not importable")
        self.assertEqual(
            sorted(map(repr, tuner.ALL_SWAP_AB_MOE_TACTICS)),
            sorted(map(repr, _all_tactics())),
        )

    def test_autotune_candidates_are_filtered(self) -> None:
        tuner = _flashinfer_swap_ab_tuner()
        if tuner is None:
            self.skipTest("FlashInfer swap-AB tuner not importable")
        candidates = _all_tactics()
        with patch.object(
            tuner, "get_valid_swap_ab_tactics", lambda runner, inputs: candidates
        ):
            # The cached wrapper installs once per process; call the body directly
            # so the patch restores the tuner afterwards.
            exclude_idle_gather_warp_swap_ab_tactics.__wrapped__()
            kept = tuner.get_valid_swap_ab_tactics(None, [])
        self.assertEqual(len(kept), NUM_TACTICS - NUM_EXCLUDED)
        self.assertFalse(any(_expected(t) for t in kept))


if __name__ == "__main__":
    unittest.main()
