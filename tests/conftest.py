import socket

import pytest


@pytest.fixture(autouse=True)
def offline_and_no_llm_env(monkeypatch):
    """Every test runs with LLM_* unset and any attempt to reach the network fails loudly."""
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT_S", "LLM_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)

    def blocked(*args, **kwargs):
        raise RuntimeError("network access attempted in a test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
