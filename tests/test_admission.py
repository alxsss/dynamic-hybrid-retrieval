import pytest

from dynamic_hybrid_retrieval.admission import AdmissionGate, Overloaded


@pytest.mark.parametrize(("waiting", "reason"), [(0, "capacity"), (1, "wait budget")])
def test_rejection_releases_capacity(waiting: int, reason: str) -> None:
    gate = AdmissionGate(1, waiting, timeout_seconds=0)
    with gate.admit(), pytest.raises(Overloaded, match=reason), gate.admit():
        pytest.fail("overloaded request was admitted")
    with pytest.raises(RuntimeError, match="handler failed"), gate.admit():
        raise RuntimeError("handler failed")
    with gate.admit():
        pass
