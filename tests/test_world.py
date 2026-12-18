import numpy as np
import pytest
import torch

from fluidhorizon.control import corrupt
from fluidhorizon.models import VARIANTS, World


@pytest.mark.parametrize("kind", VARIANTS)
def test_candidate_independence(kind):
    torch.manual_seed(2)
    model = World(kind).eval()
    z = torch.randn(3, 192, 4, 4)
    a = torch.randn(3, 5, 6, requires_grad=True)
    y = model.rollout(z, a)
    grad = torch.autograd.grad(y[:, -1].square().mean(), a)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    with torch.no_grad():
        other = model.rollout(z[1:2], a[1:2])
        torch.testing.assert_close(y[1:2], other, atol=2e-5, rtol=2e-5)
        assert model.macro(model.coarse(z), a).shape == (3, 192, 2, 2)


def test_blackout():
    x = np.full((64, 64, 3), 255, np.uint8)
    assert [i for i in range(15) if not corrupt(x, "black", i, None).any()] == [5, 6, 7]
