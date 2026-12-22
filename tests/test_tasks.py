"""tasks.py: port choice, optional groups, and that its pins match pyproject.toml."""
import socket
import tomllib

import pytest
import tasks


def test_port_free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert not tasks.port_free("127.0.0.1", port)
    assert tasks.port_free("127.0.0.1", port)


def test_want_group(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    monkeypatch.delenv("DEFORMER_X", raising=False)
    assert not tasks.want_group("DEFORMER_X", "mod")
    (tmp_path / ".venv/lib/python3.12/site-packages/mod").mkdir(parents=True)
    assert tasks.want_group("DEFORMER_X", "mod")           # unset: keep what is installed
    assert tasks.want_group("DEFORMER_X", "other", True)   # unset: installed by default
    monkeypatch.setenv("DEFORMER_X", "0")
    assert not tasks.want_group("DEFORMER_X", "mod")
    assert not tasks.want_group("DEFORMER_X", "mod", True)


def test_optional_groups_exist():
    groups = tomllib.loads((tasks.ROOT / "pyproject.toml").read_text())["dependency-groups"]
    assert {g for g, *_ in tasks.OPTIONAL_GROUPS} <= set(groups)
    assert "dev" not in groups                             # uv would install it for everyone


def test_start_refuses_without_an_install(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "CKPT", tmp_path / "missing.pt")
    with pytest.raises(SystemExit, match="not installed"):
        tasks.cmd_start([])
