"""Exercise the actual FastAPI lifespan and scheduler on CPU."""
import threading

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from fastapi.testclient import TestClient  # noqa: E402

import piston.graph_scheduler as gs  # noqa: E402
from piston.server import create_app  # noqa: E402
from test_piston_server import FakeRunner  # noqa: E402


@pytest.mark.parametrize("fault", ["allocation", "capture", None])
def test_graph_startup(monkeypatch, fault):
    class Engine:
        def __init__(self, *args):
            if fault == "allocation":
                raise RuntimeError("allocation failed")

        def warm(self):
            if fault == "capture":
                raise RuntimeError("capture failed")

    runner = FakeRunner()
    runner.model = object()
    monkeypatch.setattr(gs, "FastModel", lambda *args: None)
    monkeypatch.setattr(gs, "SlotEngine", Engine)
    app = create_app(runner, "graph", max_batch=2, max_cache_tokens=2048)
    if fault:
        with pytest.raises(RuntimeError, match="GPU worker failed to start"):
            with TestClient(app):
                pytest.fail("server accepted a failed engine")
    else:
        with TestClient(app) as client:
            assert client.get("/v1/models").status_code == 200
    assert not any(t.name == "gpu-worker" for t in threading.enumerate())
