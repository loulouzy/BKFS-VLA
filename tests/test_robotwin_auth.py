"""Checks for RoboTwin's session key without simulator or GPU dependencies."""
import secrets

import pytest

from bkfs.benchmarks.robotwin import get_authkey


@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_authkey_fails_closed(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("BKFS_ROBOTWIN_AUTHKEY", raising=False)
    else:
        monkeypatch.setenv("BKFS_ROBOTWIN_AUTHKEY", value)
    with pytest.raises(RuntimeError, match="BKFS_ROBOTWIN_AUTHKEY"):
        get_authkey()


def test_authkey_uses_current_environment(monkeypatch):
    for _ in range(2):
        key = secrets.token_hex(32)
        monkeypatch.setenv("BKFS_ROBOTWIN_AUTHKEY", key)
        assert get_authkey() == key.encode()
