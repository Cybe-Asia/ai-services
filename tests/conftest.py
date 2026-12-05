import pytest

from app import entitlements


@pytest.fixture(autouse=True)
def _entitlements_open(request, monkeypatch):
    """Feature tests run as a tenant whose plan has every module; tests marked `entitlements`
    exercise the real gate (tests/test_entitlements.py)."""
    entitlements._cache.clear()
    if request.node.get_closest_marker("entitlements"):
        return

    async def allowed(*_args, **_kwargs):
        return None

    monkeypatch.setattr(entitlements, "require_module", allowed)
    monkeypatch.setattr(entitlements, "require_for_learning_caller", allowed)
