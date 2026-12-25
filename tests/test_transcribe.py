"""app/transcribe.py and its API. The decoder tests need the optional `transcribe` group."""
import json

import pytest
import torch
import transcribe
from fastapi.testclient import TestClient

STEMS = [{"name": "drums", "rms_db": -17.0}, {"name": "bass", "rms_db": -30.0}, {"name": "sfx", "rms_db": -20.0},
         {"name": "wind", "rms_db": -45.0}]


def test_pick_stems():
    assert transcribe.pick_stems(STEMS) == ["drums", "bass"]      # sfx has no notes, wind is a leftover


def test_instruments_are_disjoint():
    names = [n for x in transcribe.INSTRUMENTS.values() for n in x]
    assert len(names) == len(set(names))


@pytest.fixture
def client(server, monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe, "weights", lambda: tmp_path / "model.safetensors")
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "result.json").write_text(json.dumps({"id": "abc", "status": "done", "input": "input.wav", "stems": STEMS}))
    return TestClient(server.app)


def test_a_finished_job_is_queued_once(server, client):
    for _ in range(2):
        assert client.post("/api/jobs/abc/transcribe").json()["status"] == "queued"
    assert server.work.get_nowait() == (server.run_transcription, "abc") and server.work.empty()
    assert client.get("/api/jobs").json()[0]["transcription"]["status"] == "queued"      # an older job without `created`


def test_transcribe_with_the_separation(server, client, monkeypatch):
    done = []
    monkeypatch.setattr(server, "separate_job", lambda i: server.jobs[i].update(status="done", stems=STEMS))
    monkeypatch.setattr(server, "run_transcription", done.append)
    for form in ({"transcribe": "true"}, {}):
        client.post("/api/separate", files={"file": ("a.wav", b"x")}, data=form)
        run, job_id = server.work.get_nowait()
        run(job_id)
        assert done == ([job_id] if form else []) and ("transcription" in server.jobs[job_id]) == bool(form)
        done.clear()
    monkeypatch.setattr(transcribe, "weights", lambda: None)   # not installed: only separated
    client.post("/api/separate", files={"file": ("a.wav", b"x")}, data={"transcribe": "true"})
    run, job_id = server.work.get_nowait()
    run(job_id)
    assert not done


def test_refused(server, client, monkeypatch):
    server.jobs["new"] = {"id": "new", "status": "separating"}
    assert client.post("/api/jobs/new/transcribe").status_code == 400
    assert client.post("/api/jobs/nope/transcribe").status_code == 404
    monkeypatch.setattr(transcribe, "weights", lambda: None)
    assert client.get("/api/transcribe").json()["available"] is False
    assert client.post("/api/jobs/abc/transcribe").status_code == 400
    assert server.work.empty()


def tone(pitch, start, end, level, seconds=4):
    t = torch.arange(seconds * transcribe.SR) / transcribe.SR
    f = 440 * 2 ** ((pitch - 69) / 12)
    env = torch.where((t >= start) & (t < end), torch.exp(-(t - start) * 2), 0)
    return level * env * sum(torch.sin(2 * torch.pi * f * h * t) / h for h in (1, 2, 3, 4))


def test_velocities_of_a_chord():
    # C4 and E4 a few Hz apart in the harmonics: the soft one must not take its level from the loud one
    played = [(.5, 1, 60, 1.0), (.5, 1, 64, .1), (1.5, 2, 60, .1), (1.5, 2, 64, 1.0), (2.5, 3, 60, 1.0), (2.5, 3, 64, 1.0)]
    wav = sum(tone(p, a, b, level) for a, b, p, level in played)
    v = transcribe.velocities(wav, [x[:3] for x in played], "piano")
    assert min(v[0], v[3], v[4], v[5]) > 70 and max(v[1], v[2]) < 60
    assert transcribe.velocities(wav, [], "piano") == []
    assert len(transcribe.velocities(torch.zeros(16000), [(.2, .5, 60), (.99, 1.5, 62), (3, 4, 60)], "bass")) == 3


def test_run_transcription(server, client, monkeypatch, tmp_path):
    client.post("/api/jobs/abc/transcribe")
    monkeypatch.setattr(server, "load_audio", lambda p: (torch.zeros(2, 44100), 44100))
    monkeypatch.setattr(transcribe, "load", lambda *a: None)

    def fake(model, stems, mix, progress):
        assert list(stems) == ["drums", "bass"] and mix[0].shape == (44100,) and mix[1] == 44100   # not resampled
        progress(1, 2)
        return {"notes": {"drums": [[0, 1, 36]], "bass": []}, "midi": {"drums": b"d", "bass": b"b", "all": b"a"}, "bpm": 120.0, "dropped": 0,
                "score": {"grid": None, "programs": {}, "notes": {}}}
    monkeypatch.setattr(transcribe, "transcribe", fake)
    server.run_transcription("abc")
    saved = json.loads((tmp_path / "abc" / "result.json").read_text())["transcription"]
    assert (saved["status"], saved["notes"]) == ("done", {"drums": 1, "bass": 0})
    assert client.get("/jobs/abc/all.mid").content == b"a"

    monkeypatch.setattr(transcribe, "transcribe", lambda *a: 1 / 0)
    server.run_transcription("abc")
    assert server.jobs["abc"]["transcription"]["status"] == "error" and server.jobs["abc"]["status"] == "done"


@pytest.fixture
def model():
    tm = pytest.importorskip("muscriptor.transcription_model")
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    torch.manual_seed(0)
    lm = tm._build_model(torch.device("cpu"), tm._ModelConfig(dim=64, num_heads=2, num_layers=2, card=1395)).eval()
    return tm.TranscriptionModel(lm, MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001), torch.device("cpu"))


def test_decoder_matches_the_library(model):
    """Two rows at different positions, one with a prompt, against LMModel.generate on each alone."""
    lm, tok = model._model, model._tokenizer
    wav, prompt = torch.randn(2, transcribe.CHUNK) * 0.1, [[], tok.tie_section_token_ids([(0, 60), (0, 64)])]
    dec = transcribe.Decoder(lm, 2, cache=640)
    dataset = lm.condition_provider.conditioners["dataset_name"]
    with torch.inference_mode():
        for row, name in enumerate(["piano", "strings"]):
            part = transcribe.make_part(model, name, wav[row])
            banned = torch.zeros(lm.card, dtype=torch.bool)
            banned[1393:] = banned[part.forbidden] = True
            seq = lm.emb(torch.tensor([[lm.initial_token_id, *prompt[row]]]))
            dec.start(row, torch.cat([part.mel, dataset(dataset.tokenize([None]))[0], part.group, seq], 1), banned)
        ours = []
        for _ in range(12):
            ours.append(dec.tok.clone())
            dec.step(576)
    for row, name in enumerate(["piano", "strings"]):
        from muscriptor.tokenizer.mt3 import instrument_group_from_names
        names, n = transcribe.INSTRUMENTS[name], len(prompt[row])
        ref = [int(t) for t in lm.generate(prompt=torch.tensor([prompt[row]]) if n else None, max_gen_len=n + 12, use_sampling=False,
                                           conditions=model._build_conditions(wav[row][None], instrument_group_from_names(names)),
                                           forbidden_tokens=tok.forbidden_token_ids(names))]
        assert ref[n:] == [int(t[row]) for t in ours]


def test_decode_carries_held_notes_and_drops_endless_chunks(model, monkeypatch):
    tok = model._tokenizer
    t = lambda kind, value: tok._token_index[(kind, value)]
    tie, note = t("tie", 0), [t("program", 0), t("velocity", 1), t("pitch", 60)]
    # chunk 0 starts a note and leaves it on; 1 only ends; 2 never ends, so 3 has no prompt; 3 starts another note
    script = {0: [tie, *note, tok.eos_id], 1: [tok.eos_id], 2: [t("shift", 5)], 3: [tie, *note, tok.eos_id]}

    class Fake:
        def __init__(self, lm, rows):
            self.rows, self.pos, self.tok = torch.arange(rows), torch.zeros(rows, dtype=torch.long), torch.zeros(rows, dtype=torch.long)
            self.left = [[] for _ in range(rows)]

        def start(self, row, prefix, banned):
            self.left[row] = list(script[int(prefix[0, 0, 0])])
            self.step(0, [row])

        def step(self, end, rows=None):
            for r in self.rows.tolist() if rows is None else rows:
                self.tok[r] = self.left[r].pop(0) if len(self.left[r]) > 1 else (self.left[r] or [0])[0]
    monkeypatch.setattr(transcribe, "Decoder", Fake)
    monkeypatch.setattr(transcribe, "MAX_TOKENS", 30)
    mel = torch.arange(4.0)[:, None, None].expand(4, 501, 64)
    part = transcribe.Part("piano", mel, torch.zeros(1, 1, 64), [], [[] for _ in range(4)])
    seen = []
    assert transcribe.decode(model, [part], lambda done, total: seen.append((done, total))) == 1
    held = tok.tie_section_token_ids([(0, 60)])
    assert part.tokens == [[tie, *note], held, [], [tie, *note]]
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    ends = [(e.start_event.start_time, e.end_time) for e in transcribe.events(model, part) if hasattr(e, "end_time")]
    assert ends[0] == (0.0, 10.0)      # up to the dropped chunk


def test_cuts_where_the_stem_is_quiet(model):
    wav = torch.sin(torch.arange(20 * transcribe.CHUNK) * 0.1)
    wav[3 * transcribe.CHUNK - 3000:3 * transcribe.CHUNK + 3000] *= 1e-3
    assert transcribe.quiet_cuts("keys", wav) == [3]
    assert transcribe.quiet_cuts("drums", wav) == list(range(1, 20))
    part = transcribe.Part("keys", torch.zeros(20, 1, 1), torch.zeros(1, 1, 1), [], [[] for _ in range(20)], [3])
    assert [(s.i, s.end) for s in transcribe.sections(model, part)] == [(0, 3), (3, 11), (11, 20)]
