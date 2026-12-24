import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _eager(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


@pytest.mark.parametrize("clamp_value", [3.5, 10.0])
@pytest.mark.parametrize("shape", [(1, 64), (7, 1000), (300, 4096)])
def test_clamped_relu2_is_bit_identical_to_the_eager_ops(shape, clamp_value):
    from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2

    torch.manual_seed(0)
    # Wide enough to cross the soft clamp in both directions.
    x = (torch.randn(shape, device="cuda") * 3 * clamp_value).bfloat16()
    assert torch.equal(clamped_relu2(x, clamp_value), _eager(x, clamp_value))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
