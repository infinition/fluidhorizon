import numpy as np

from fluidhorizon.transport import Transport, compose, signature, sketch, third


def test_signatures():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(11, 6))
    b = rng.normal(size=(14, 6))
    ab = np.vstack([a, b])
    for x, y in zip(signature(ab), compose(signature(a), signature(b))):
        np.testing.assert_allclose(x, y, atol=1e-12)
    np.testing.assert_allclose(
        third(ab), third(np.repeat(ab / 3, 3, axis=0)), atol=1e-11
    )
    np.testing.assert_allclose(
        third(ab), -third(-ab[::-1]).transpose(2, 1, 0), atol=1e-11
    )


def test_ties():
    x = np.arange(12).reshape(4, 3)
    bank = [np.zeros((2, 6))] * 4
    m = Transport(x, bank, "sum")
    assert np.all(m.cost(x, bank) == 0)


def test_collision():
    p, lift, g = np.eye(6)[[0, 1, 5]]

    def loop(move, down):
        return np.stack([down, g, -down, move, down, -g, -down, -move])

    a = np.vstack([loop(p, lift), loop(-p, 0 * lift)])
    b = np.vstack([loop(-p, lift), loop(p, 0 * lift)])
    np.testing.assert_array_equal(sketch(a, "area"), sketch(b, "area"))
    assert not np.allclose(sketch(a, "third"), sketch(b, "third"))


def test_rank_and_pairs():
    import torch

    from fluidhorizon.diagnostic import effective_rank, sensitivity

    assert effective_rank(torch.zeros(8, 3)) == 0
    assert abs(effective_rank(torch.eye(4)) - 3) < 1e-6
    assert sensitivity(torch.zeros(8, 3)) == (0, 0.5)
    assert sensitivity(torch.eye(2).repeat(4, 1))[1] == 1
