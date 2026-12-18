from fluidhorizon.reflex import threshold


def test_confidence_ties():
    correct = [dict(confidence=1.0, held=True) for _ in range(50)]
    error = dict(confidence=1.0, held=False)
    assert threshold(correct[:-1]) is None
    assert threshold(correct + [error]) is None
    assert threshold(correct + [dict(confidence=0.8, held=False)]) == 1.0
