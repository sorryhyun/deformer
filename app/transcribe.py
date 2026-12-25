"""Stems -> notes and MIDI with MuScriptor (optional `transcribe` group).

MuScriptor writes a 5 s chunk of audio as a sequence of note tokens. Its own generate loop runs one chunk at a time,
since each chunk's prompt is the notes the previous chunk left sounding. A song has several stems, though, and those
do not depend on each other: `decode` keeps one row of a batch busy per stem and refills a row as soon as its chunk
ends. Long stems are cut into sections that run side by side, too. The model and greedy choice are the library's, and
so are the prompts, except after a chunk that leaves nothing sounding (see `decode`); private parts of muscriptor
0.4.0 are used, so check this file when its pin in pyproject.toml changes.
"""
import dataclasses
import importlib.util
import math
import time
from pathlib import Path

import cleanup
import hf
import score
import torch
import torch.nn.functional as F
import torchaudio

REPO, REV = "MuScriptor/muscriptor-large", "8809fdfbed2affa7ade94a7059e746e3880720e7"
SR, CHUNK = 16000, 5 * 16000   # what the model was trained on
ROWS = 12                      # chunks decoded together
SECTION = 8                    # chunks (40 s) a section has at least, when it is not cut where the stem is quiet
QUIET_CUT = -40                # dB under the stem's loud parts: a chunk boundary this quiet is always a cut
MAX_TOKENS = 960               # per chunk. A stem's busiest chunks take about 450; more is the model looping on noise
CACHE = 1536                   # KV positions per row: audio 501, conditions, prompt and MAX_TOKENS
SYNC = 4                       # decode steps between looks at the tokens (each look waits for the GPU)

# The MuScriptor instruments each stem may contain. The sets are disjoint, so the stems' tracks do not mix in the
# merged MIDI. sitar has no MuScriptor instrument and sfx no notes.
INSTRUMENTS = {
    "drums": ["drums"],
    "bass": ["electric_bass", "acoustic_bass"],
    "vocals": ["voice"],
    "piano": ["acoustic_piano"],
    "ac_guitar": ["acoustic_guitar"],
    "e_guitar": ["clean_electric_guitar", "distorted_electric_guitar"],
    "wind": ["trumpet", "trombone", "tuba", "french_horn", "brass_section", "soprano_and_alto_sax", "tenor_sax",
             "baritone_sax", "oboe", "english_horn", "bassoon", "clarinet", "flutes"],
    "pitched_perc": ["chromatic_percussion", "timpani"],
    "keys": ["electric_piano", "organ", "synth_lead", "synth_pad"],
    "strings": ["violin", "viola", "cello", "contrabass", "orchestral_harp", "string_ensemble", "synth_strings"],
}
LOUD = 112     # velocity of a stem's loud notes (the 95th percentile)
QUIET_DB = 20   # stems this far below the loudest one are mostly leftovers of the separation, which come out as noise notes


def installed() -> bool:
    return importlib.util.find_spec("muscriptor") is not None


def weights() -> Path | None:
    """The downloaded checkpoint in the Hugging Face cache, or None (also when the group is not installed)."""
    if not installed():
        return None
    from huggingface_hub import try_to_load_from_cache
    p = try_to_load_from_cache(REPO, "model.safetensors", revision=REV)
    return Path(p) if isinstance(p, str) else None


def download(tqdm_class=None):
    """`make download` and the page run this: the checkpoint (gated: needs a Hugging Face token whose account accepted
    its terms) and the beat tracker's."""
    from beat_this.inference import load_model
    from huggingface_hub import hf_hub_download
    hf_hub_download(REPO, "model.safetensors", revision=REV, token=hf.token()[0], tqdm_class=tqdm_class)
    load_model("final0", "cpu")


def pick_stems(stems: list[dict]) -> list[str]:
    """The stems worth transcribing, from a job's stem list (name, rms_db)."""
    loudest = max(s["rms_db"] for s in stems)
    return [s["name"] for s in stems if s["name"] in INSTRUMENTS and s["rms_db"] >= loudest - QUIET_DB]


def load(path: Path, device: str):
    """TranscriptionModel with fp16 linears; embeddings, norms and the residual stay fp32, as under the library's autocast."""
    from muscriptor import transcription_model as tm
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from safetensors.torch import load_file
    lm = tm._build_model(torch.device(device), tm._CONFIGS["large"]).to(device).eval()
    if device != "cpu":
        for m in lm.transformer.layers:
            m.self_attn.in_proj_weight.data = m.self_attn.in_proj_weight.data.half()
            for x in (m.self_attn.out_proj, m.linear1, m.linear2):
                x.half()
        torch.cuda.empty_cache()
    lm.load_state_dict(tm._remap_single_codebook_keys(load_file(path)))   # from the CPU: never two copies on the GPU
    tok = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    return tm.TranscriptionModel(lm, tok, torch.device(device))


@dataclasses.dataclass
class Part:
    """One stem on its way through the decoder."""
    name: str
    mel: torch.Tensor          # [chunks, 501, dim], projected to the model's width
    group: torch.Tensor        # [1, instruments, dim]
    forbidden: list[int]
    tokens: list[list[int]]    # per chunk, without EOS
    quiet: list[int] = dataclasses.field(default_factory=list)   # chunks that can start without the one before


@dataclasses.dataclass
class Section:
    """Chunks [i, end) of a part, decoded in order: each one's prompt is the notes the one before left sounding."""
    part: Part
    i: int
    end: int
    tracker: object            # OpenNoteTracker: which notes are still sounding
    free: bool = True          # chunk i has no prompt: the model itself says what is sounding


class Decoder:
    """Greedy decoding of ROWS independent sequences, each at its own position in a preallocated KV cache."""

    def __init__(self, lm, rows: int, cache: int = CACHE):
        self.lm = lm
        t = lm.transformer
        a = t.layers[0].self_attn
        w = a.in_proj_weight
        self.heads, self.head_dim, self.dtype = a.num_heads, a.dim_per_head, w.dtype
        self.kv = [torch.zeros(2, rows, a.num_heads, cache, a.dim_per_head, device=w.device, dtype=w.dtype) for _ in t.layers]
        self.rows = torch.arange(rows, device=w.device)
        self.slots = torch.arange(cache, device=w.device)
        self.banned = torch.zeros(rows, lm.card, dtype=torch.bool, device=w.device)
        self.tok = torch.zeros(rows, dtype=torch.long, device=w.device)    # chosen, not fed yet
        self.pos = torch.zeros(rows, dtype=torch.long, device=w.device)    # where it goes
        self.graphs, self.pool = {}, None

    def _body(self, x, positions, attend):
        """x [B, T, C] in fp32 through the layers; attend(layer index, q, k, v) returns [B, H, T, D]."""
        from muscriptor.modules.transformer import create_sin_embedding
        t = self.lm.transformer
        x = x + create_sin_embedding(positions[..., None], x.shape[-1], max_period=t.max_period)
        b, n, c = x.shape
        for i, layer in enumerate(t.layers):
            qkv = F.linear(layer.norm1(x).to(self.dtype), layer.self_attn.in_proj_weight)
            q, k, v = qkv.view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            x = x + layer.self_attn.out_proj(attend(i, q, k, v).transpose(1, 2).reshape(b, n, c))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x).to(self.dtype))))
        return self.lm.linear(self.lm.out_norm(x[:, -1]))

    def _pick(self, logits, banned):
        return logits.float().masked_fill(banned, -torch.inf).argmax(-1)

    def start(self, row: int, prefix: torch.Tensor, banned: torch.Tensor):
        """Fill a row's cache with a new chunk's prefix [1, T, C] and choose its first token."""
        n = prefix.shape[1]

        def attend(i, q, k, v):
            self.kv[i][0, row, :, :n], self.kv[i][1, row, :, :n] = k[0], v[0]
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.banned[row] = banned
        self.tok[row] = self._pick(self._body(prefix, self.slots[None, :n], attend), banned)[0]
        self.pos[row] = n

    def _step(self, end: int):
        mask = (self.slots[:end] > self.pos[:, None])[:, None, None]

        def attend(i, q, k, v):
            self.kv[i][0, self.rows, :, self.pos], self.kv[i][1, self.rows, :, self.pos] = k[:, :, 0], v[:, :, 0]
            # one query: two plain matrix products are faster than SDPA's masked kernel
            score = (self.kv[i][0, :, :, :end] @ (q * self.head_dim ** -0.5).transpose(2, 3)).transpose(2, 3).float()
            return score.masked_fill(mask, -torch.inf).softmax(-1).to(self.dtype) @ self.kv[i][1, :, :, :end]
        self.tok.copy_(self._pick(self._body(self.lm.emb(self.tok[:, None]), self.pos[:, None], attend), self.banned))
        self.pos += 1

    def step(self, end: int):
        """Feed every row's token and choose the next one; `end` is past every row's position.

        On the GPU a step is recorded once per `end` as a CUDA graph and replayed: launching its ~1000 small kernels
        from Python takes longer than running them.
        """
        if self.tok.device.type != "cuda":
            return self._step(end)
        if end not in self.graphs:
            self._step(end)                                 # the real step; capturing below runs nothing
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._step(end)
            self.graphs[end] = g
            self.pool = self.pool or g.pool()
        else:
            self.graphs[end].replay()


def make_part(model, name: str, wav: torch.Tensor) -> Part:
    """wav: [N] mono at SR."""
    from muscriptor.tokenizer.mt3 import instrument_group_from_names
    cond, tok = model._model.condition_provider.conditioners, model._tokenizer
    mel, inst = cond["self_wav"], cond["instrument_group"]
    wav = F.pad(wav, (0, -len(wav) % CHUNK)).view(-1, 1, CHUNK)
    spec = torch.cat([mel.mel_spec_transform(w.to(model._device)) for w in wav.split(16)])[:, 0].transpose(1, 2)
    emb = mel.output_proj(torch.log(spec + mel.eps))
    emb[:, CHUNK // mel.hop_length:] = 0            # the library masks the frame centred on the chunk's end
    names = INSTRUMENTS[name]
    return Part(name, emb, inst(inst.tokenize([instrument_group_from_names(names)]))[0], tok.forbidden_token_ids(names),
                [[] for _ in emb], quiet_cuts(name, wav.flatten()))


def quiet_cuts(name: str, wav: torch.Tensor) -> list[int]:
    """The chunks of a stem (whole chunks of audio) that start where nothing sounds. Drum notes are never held."""
    n, w = len(wav) // CHUNK, SR // 10
    if name == "drums":
        return list(range(1, n))
    loud = wav.view(-1, w).square().mean(1).quantile(.95) * 10 ** (QUIET_CUT / 10)
    return [i for i in range(1, n) if wav[i * CHUNK - w:i * CHUNK + w].square().mean() < loud]


def sections(model, part: Part) -> list[Section]:
    """Cut at the quiet boundaries, and what is still long into even pieces."""
    from muscriptor.events import OpenNoteTracker
    tok, n = model._tokenizer, len(part.mel)
    cuts = []
    for a, b in zip([0, *part.quiet], [*part.quiet, n]):
        k = max(1, (b - a) // SECTION)
        cuts += [a + (b - a) * j // k for j in range(k)]
    cuts.append(n)
    return [Section(part, a, b, OpenNoteTracker(tok._vocab, tok.frame_rate)) for a, b in zip(cuts, cuts[1:])]


def boundary(part: Part, i: int):
    from muscriptor.events import ChunkBoundary
    return ChunkBoundary(i * CHUNK / SR, (i + 1) * CHUNK / SR if i + 1 < len(part.mel) else None)


@torch.inference_mode()
def decode(model, parts: list[Part], progress=lambda done, total: None, rows: int = ROWS) -> int:
    """Fill in every part's tokens; returns how many chunks were dropped because the model did not stop.

    The library tells every chunk but the first which notes are held over, also when there are none. Told so, the
    model sometimes ends a loud chunk at once, and the empty chunk leads to the next one: 25 s of a synth pad were
    lost that way. So a chunk is prompted only if notes are held.
    """
    lm, tok = model._model, model._tokenizer
    tie = tok.tie_section_token_ids([])[0]
    dataset = lm.condition_provider.conditioners["dataset_name"]
    no_dataset = dataset(dataset.tokenize([None]))[0]
    waiting = sorted((s for p in parts for s in sections(model, p)), key=lambda s: s.end - s.i)   # popped from the end
    dec = Decoder(lm, min(rows, len(waiting)))
    busy: list[Section | None] = [None] * len(dec.rows)
    length = [0] * len(busy)                                # host copy of dec.pos
    total, done, dropped = sum(len(p.mel) for p in parts), 0, 0

    def begin(row: int, s: Section):
        s.tracker.feed(boundary(s.part, s.i))
        held = s.tracker.open_keys()
        s.free, prompt = not held, tok.tie_section_token_ids(held) if held else []
        for t in prompt:
            s.tracker.feed(t)
        s.part.tokens[s.i] = prompt
        seq = lm.emb(torch.tensor([[lm.initial_token_id, *prompt]], device=dec.tok.device))
        prefix = torch.cat([s.part.mel[s.i:s.i + 1], no_dataset, s.part.group, seq], dim=1).float()
        banned = torch.zeros(lm.card, dtype=torch.bool, device=dec.tok.device)
        banned[1393:] = True                                # reserved ids, as in the library
        banned[s.part.forbidden] = True
        dec.start(row, prefix, banned)
        busy[row], length[row] = s, prefix.shape[1]

    while True:
        for row, s in enumerate(busy):
            if s is None and waiting:
                begin(row, waiting.pop())
        if not any(busy):
            return dropped
        end = min(CACHE, math.ceil((max(length) + SYNC) / 128) * 128)
        chosen = []
        for _ in range(SYNC):
            chosen.append(dec.tok.clone())
            dec.step(end)
        for row, new in enumerate(torch.stack(chosen, 1).tolist()):
            length[row] += SYNC
            s = busy[row]
            if s is None:
                length[row] = 0
                dec.pos[row] = 0                            # an idle row keeps running, in place
                continue
            out = s.part.tokens[s.i]
            for t in new:
                endless = len(out) >= MAX_TOKENS or length[row] + SYNC > CACHE
                if t == tok.eos_id or endless:
                    if endless:                             # its notes are noise: leave the chunk empty
                        dropped += 1
                        out.clear()
                        s.tracker._open.clear()
                    done += 1
                    progress(done, total)
                    s.i += 1
                    busy[row], length[row] = None, 0
                    if s.i < s.end:
                        begin(row, s)
                    break
                out.append(t)
                s.tracker.feed(t)
                if s.free and t == tie:
                    s.free = False
                    if s.i:                                 # sounding since before this chunk, says the model
                        s.tracker._open.update((k, 0.0) for k in s.tracker._tie_set)


def events(model, part: Part) -> list:
    from muscriptor.events import decode_model_tokens
    stream = (x for i, toks in enumerate(part.tokens) for x in (boundary(part, i), *toks))
    return list(decode_model_tokens(stream, model._tokenizer._vocab, model._instrument_for_program, model._tokenizer.frame_rate))


def velocities(wav: torch.Tensor, notes: list[tuple[float, float, int]], stem: str) -> list[int]:
    """How hard each note (start, end, pitch) is played, 1-127, from the stem itself: MuScriptor does not predict it.

    Non-negative matrix factorization of the stem's spectrogram with one spectrum per pitch (or drum), which may only
    sound where the notes say so. That splits chords and drums hit together, where the energy at a note's own
    frequencies would mix them up; two notes an octave apart that only ever sound together stay ambiguous. A note's
    level is its pitch's activation just after the onset.
    """
    if not notes:
        return []
    drums = stem == "drums"
    n, hop = (1024, 160) if drums else (2048, 160)          # 10 ms frames
    spec = torch.stft(wav, n, hop, window=torch.hann_window(n, device=wav.device), return_complex=True).abs() + 1e-7
    bins, frames = spec.shape
    pitches, row = torch.tensor([p for *_, p in notes], device=wav.device).unique(return_inverse=True)
    onset = [min(round(a * SR / hop), frames - 1) for a, _, _ in notes]
    act = torch.zeros(len(pitches), frames, device=wav.device)
    for k, x, (_, end, _) in zip(row.tolist(), onset, notes):
        ring = .4 if drums else .2                          # it sounds on after its end, and the window sees it early
        act[k, max(0, x - n // hop // 4):round((end + ring) * SR / hop) + 1] = 1
    if drums:                                               # a first guess: the average of the frames with that drum
        basis = spec @ act.T
    else:                                                   # a peak at each harmonic, wider for higher ones (inharmonic)
        f0 = 440 * 2 ** ((pitches - 69) / 12) * n / SR
        peaks = f0 * torch.arange(1, 21, device=wav.device)[:, None]                       # [harmonics, pitches]
        off = (torch.arange(bins, device=wav.device)[:, None, None] - peaks) / (1 + .02 * peaks)
        basis = (torch.exp(-off ** 2) / torch.arange(1, 21, device=wav.device)[:, None]).sum(1) + 1e-4
    basis /= basis.sum(0)
    act *= spec.mean()
    for _ in range(30):                                     # multiplicative updates: a zero in `act` stays zero
        act *= basis.T @ (spec / (basis @ act + 1e-7))
        basis *= (spec / (basis @ act + 1e-7)) @ act.T / (act.sum(1) + 1e-9)
        scale = basis.sum(0) + 1e-9
        basis /= scale
        act *= scale[:, None]
    window = slice(0, 8) if drums else slice(4, 20) if stem in ("vocals", "wind", "strings") else slice(2, 12)
    db = 20 * torch.log10(torch.stack([act[k, x:][window].amax() if x + window.start < frames else act[k, x]
                                       for k, x in zip(row.tolist(), onset)]) + 1e-7)
    # Amplitude goes with the square of the velocity, as in General MIDI, and the loud notes are at LOUD. Each drum
    # has its own scale: the synth's hi-hat is already quieter than its kick.
    loud = torch.stack([db[row == k].quantile(.95) for k in range(len(pitches))])[row] if drums else db.quantile(.95)
    return (LOUD * 10 ** ((db - loud) / 40)).round().clamp(1, 127).int().tolist()


def transcribe(model, stems: dict[str, tuple[torch.Tensor, int]], mix: tuple[torch.Tensor, int], progress=lambda done, total: None) -> dict:
    """Mono stems and mix, each with its own sample rate -> what `finish` returns and "dropped": chunks the model got stuck on."""
    from muscriptor.events import NoteEndEvent
    with torch.inference_mode():
        parts = [make_part(model, name, resample(*wav)) for name, wav in stems.items()]
    dropped = decode(model, parts, progress)
    raw = {p.name: sorted([e.start_event.start_time, e.end_time, e.start_event.pitch, e.start_event.instrument]
                          for e in events(model, p) if isinstance(e, NoteEndEvent)) for p in parts}
    played = sorted({r[3] for rows in raw.values() for r in rows})
    programs = {i: 128 if i == "drums" else model._program_for_instrument(i) for i in played}
    return {**finish(raw, programs, stems, mix, str(model._device)), "dropped": dropped}


def resample(wav: torch.Tensor, sr: int) -> torch.Tensor:
    return torchaudio.functional.resample(wav, sr, SR)


def finish(raw: dict[str, list], programs: dict[str, int], stems: dict[str, tuple[torch.Tensor, int]],
           mix: tuple[torch.Tensor, int], device: str) -> dict:
    """The model's notes ({stem: [[start, end, pitch, instrument], ...]}) -> {"notes": {stem: [[start, end, pitch, velocity], ...]},
    "score": what score.py writes files from, "midi": {stem or "all": bytes}, "bpm"}. Does not need the model or a GPU."""
    from muscriptor.utils.beats import BeatDetectionError, detect_grid
    rows = {}
    for name, notes in raw.items():
        notes = cleanup.clean(name, notes, *stems[name])
        vs = velocities(resample(*stems[name]).to(device), [(a, b, pitch) for a, b, pitch, _ in notes], name)
        rows[name] = sorted([a, b, pitch, v, instrument] for (a, b, pitch, instrument), v in zip(notes, vs))
    try:   # one tempo and one onset correction for all files, so they line up in a DAW
        # the mix as it is: beat_this wants 22 kHz, and from the transcriber's 16 kHz it loses the beat of some songs
        grid = detect_grid(mix[0][None], mix[1], device=device)
        grid = dataclasses.asdict(grid.with_onset_delay([r[0] for x in rows.values() for r in x]))
        grid["beats"] = grid["beats"].tolist()
    except BeatDetectionError as e:
        print(f"no beat grid: {e}", flush=True)
        grid = None
    data = {"grid": grid, "programs": programs, "levels": {name: cleanup.level(*stems[name]) for name in rows}, "notes": rows, "raw": raw}
    return {"notes": {name: [[round(a, 2), round(b, 2), pitch, v] for a, b, pitch, v, _ in x] for name, x in rows.items()},
            "score": data, "midi": {name: score.to_midi(data, name) for name in [*rows, "all"]},
            "bpm": round(grid["bpm"], 1) if grid else None}
