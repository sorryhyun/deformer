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


@pytest.mark.parametrize("generation, env, expected", [
    (12, {}, {"fa2-sm120", "int8"}),
    (8, {}, {"fa2-sm80", "int8"}),
    (7, {}, {"int8"}),                                     # RTX 20-series: no FlashAttention wheel
    (0, {}, {"int8"}),
    (12, {"DEFORMER_FA2": "0"}, {"int8"}),
    (8, {"DEFORMER_INT8": "0"}, {"fa2-sm80"}),
])
def test_kernel_groups(monkeypatch, generation, env, expected):
    monkeypatch.setattr(tasks, "gpu_generation", lambda: generation)
    for var in ("DEFORMER_FA2", "DEFORMER_INT8"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    assert {g for g, want in tasks.kernel_groups().items() if want} == expected


@pytest.mark.parametrize("out, expected", [("12.0\n", 12), ("8.9\n8.6\n", 8), ("7.5\n12.0\n", 12), ("", 0), ("[N/A]\n", 0)])
def test_gpu_generation(monkeypatch, out, expected):
    monkeypatch.setattr(tasks.subprocess, "run", lambda *a, **k: tasks.subprocess.CompletedProcess(a, 0, out))
    assert tasks.gpu_generation() == expected


def test_groups_match_pyproject():
    pyproject = tomllib.loads((tasks.ROOT / "pyproject.toml").read_text())
    groups = set(tasks.kernel_groups())
    assert groups <= set(pyproject["dependency-groups"])
    assert set(pyproject["tool"]["uv"]["default-groups"]) <= groups   # not `test`


def test_start_refuses_without_an_install(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "CKPT", tmp_path / "missing.pt")
    with pytest.raises(SystemExit, match="not installed"):
        tasks.cmd_start([])


def test_transcribe_is_opt_in_and_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    monkeypatch.delenv("DEFORMER_TRANSCRIBE", raising=False)
    assert not tasks.want_transcribe()
    (tmp_path / ".venv" / "lib" / "python3.12" / "site-packages" / "muscriptor").mkdir(parents=True)
    assert tasks.want_transcribe()
    monkeypatch.setenv("DEFORMER_TRANSCRIBE", "0")
    assert not tasks.want_transcribe()
    pyproject = tomllib.loads((tasks.Path(tasks.__file__).parent / "pyproject.toml").read_text())
    assert "transcribe" in pyproject["dependency-groups"] and "transcribe" not in pyproject["tool"]["uv"]["default-groups"]


def test_fission_is_opt_in_and_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "FISSION_DIR", tmp_path / "StemFission")
    monkeypatch.delenv("DEFORMER_FISSION", raising=False)
    assert not tasks.want_fission()
    (tmp_path / "StemFission").mkdir()
    assert tasks.want_fission()
    monkeypatch.setenv("DEFORMER_FISSION", "0")
    assert not tasks.want_fission()


def test_fission_files_match():
    import fission
    assert {f"stem-fission-{name}-{f}.pt" for name, files in fission.FILES.items() for f in files} == set(tasks.FISSION_SHA)
    assert (fission.SOURCE, fission.WEIGHTS) == (tasks.FISSION_DIR, tasks.FISSION_WEIGHTS_DIR)
    assert fission.INT8_WEIGHTS == tasks.FISSION_INT8_CKPT
