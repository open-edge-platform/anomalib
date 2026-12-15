# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import ssl
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from utils import system_certs


@pytest.fixture(autouse=True)
def reset_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ssl, "SSLContext", ssl.SSLContext)
    monkeypatch.delenv(system_certs.DISABLE_ENV_VAR, raising=False)


def _fake_truststore(monkeypatch: pytest.MonkeyPatch, on_inject: Callable[[], None] | None = None) -> list[int]:
    """Install a fake ``truststore`` module and return a list recording injection calls."""
    calls: list[int] = []
    original = ssl.SSLContext
    module: Any = types.ModuleType("truststore")
    module.SSLContext = type("FakeTrustStoreContext", (), {})

    def inject_into_ssl() -> None:
        # Like truststore, patch ``ssl`` first, then do steps that may fail.
        calls.append(1)
        monkeypatch.setattr(ssl, "SSLContext", module.SSLContext)
        if on_inject is not None:
            on_inject()

    module.inject_into_ssl = inject_into_ssl
    module.extract_from_ssl = lambda: monkeypatch.setattr(ssl, "SSLContext", original)
    monkeypatch.setitem(sys.modules, "truststore", module)
    return calls


class TestUseSystemCertificateStore:
    def test_injects_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = _fake_truststore(monkeypatch)

        assert system_certs.use_system_certificate_store() is True
        assert system_certs.use_system_certificate_store() is True
        assert calls == [1]

    def test_reinjects_when_patch_was_undone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = ssl.SSLContext
        calls = _fake_truststore(monkeypatch)

        assert system_certs.use_system_certificate_store() is True
        monkeypatch.setattr(ssl, "SSLContext", original)  # e.g. truststore.extract_from_ssl()

        assert system_certs.use_system_certificate_store() is True
        assert calls == [1, 1]

    @pytest.mark.parametrize("value", ["1", "true", "YES"])
    def test_can_be_disabled(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        original = ssl.SSLContext
        calls = _fake_truststore(monkeypatch)
        monkeypatch.setenv(system_certs.DISABLE_ENV_VAR, value)

        assert system_certs.use_system_certificate_store() is False
        assert calls == []
        assert ssl.SSLContext is original

    def test_failure_does_not_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = ssl.SSLContext

        def broken() -> None:
            raise RuntimeError("boom")

        calls = _fake_truststore(monkeypatch, on_inject=broken)

        assert system_certs.use_system_certificate_store() is False
        assert ssl.SSLContext is original  # partial patch rolled back
        assert system_certs.use_system_certificate_store() is False  # retried, not a stale True
        assert calls == [1, 1]

    def test_patches_ssl_context(self) -> None:
        truststore = pytest.importorskip("truststore")
        original = ssl.SSLContext
        try:
            assert system_certs.use_system_certificate_store() is True
            assert ssl.SSLContext is truststore.SSLContext
        finally:
            truststore.extract_from_ssl()
            assert ssl.SSLContext is original
