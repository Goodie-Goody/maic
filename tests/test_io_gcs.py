"""The shared GCS client is made once and never deadlocks (fake storage module)."""
import sys, types, threading
from maic import io


def test_gcs_client_created_once(monkeypatch):
    made = []

    class FakeClient:
        def __init__(self):
            made.append(1)

    storage = types.SimpleNamespace(Client=FakeClient)
    cloud = types.ModuleType("google.cloud"); cloud.storage = storage
    monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", storage)
    monkeypatch.setattr(io, "_GCS_CLIENT", None)

    out = []
    t = threading.Thread(target=lambda: out.append(io._gcs()), daemon=True)
    t.start(); t.join(timeout=5)
    assert not t.is_alive(), "_gcs() hung"
    assert isinstance(out[0], FakeClient) and io._gcs() is out[0] and len(made) == 1
