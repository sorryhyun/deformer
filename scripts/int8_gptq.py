"""GPTQ calibration and evaluation of the int8 De-Mix linears (app/int8_linear.py). Needs the `int8` group and a GPU.

    P=.venv/bin/python
    $P scripts/int8_gptq.py collect a=song1.webm b=song2.flac      # per-song Hessians -> WORK/H_a.pt, H_b.pt
    $P scripts/int8_gptq.py solve new.safetensors a b              # GPTQ on the sum of those songs' Hessians
    $P scripts/int8_gptq.py eval app new.safetensors rtn -s a=song1.webm c=song3.webm

`eval` prints each variant's SNR against an fp32 pass and the paired difference from the first variant. A variant is
`app` (what the server runs), `rtn` (round-to-nearest), `fp16` (no int8) or a safetensors file, optionally followed by
    :float=SPEC   the matching linears in fp16 instead of the app's choice (`:float=none`: all 72 in int8)
    :only=SPEC    only the matching linears in int8 (how much error a group makes on its own)
SPEC joins terms with `+`; a term is a kind (time.qkv time.out freq.qkv freq.out fc1 fc2), a block (b8) or both (fc2@b8).

Any change moves a single segment by about 2 dB either way, so compare on 30 or more segments, and keep a song or two
out of the calibration. The default calibration and evaluation starts do not overlap. Close the web UI first: `collect`
takes about 12 GB of VRAM. WORK (checkpoints/gptq-work, --work) grows by about 600 MB per song.
The weights are an adaptation of Meta's checkpoint: CC BY-NC 4.0.
"""
import argparse
import gc
import json
import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import av
import numpy as np
import torch
import torchaudio
from deformer import load_model

import int8_linear
import lowmem

CKPT = ROOT / "checkpoints" / "deformer_m.pt"
APP_WEIGHTS = ROOT / "checkpoints" / "deformer_m_demix_int8_gptq.safetensors"
SR = 44100
CAL_STARTS = [60, 76, 92, 108, 124, 140, 156]           # seconds; what the published weights used
EVAL_STARTS = [12, 44, 70, 86, 102, 118, 150, 176]


def load_audio(path) -> torch.Tensor:
    """[2, N] at the model rate."""
    with av.open(str(path)) as f:
        stream = f.streams.audio[0]
        sr = stream.codec_context.rate
        res = av.AudioResampler(format="flt", layout="stereo", rate=sr)
        chunks = [r.to_ndarray() for fr in f.decode(stream) for r in res.resample(fr)]
        chunks += [r.to_ndarray() for r in res.resample(None)]
    wav = torch.from_numpy(np.ascontiguousarray(np.concatenate(chunks, 1).reshape(-1, 2).T))
    return torchaudio.functional.resample(wav, sr, SR)


def segments(path, starts, seg):
    """(start, [1, 2, seg]) for the starts that fit in the song and are not silent."""
    wav = load_audio(path)
    for t in starts:
        x = wav[:, t * SR:t * SR + seg]
        if x.shape[1] < seg or x.pow(2).mean().sqrt() < 1e-3:       # -60 dBFS: SNR means nothing there
            print(f"  {Path(path).name}: skipping {t} s (past the end or silent)", flush=True)
            continue
        yield t, x[None].cuda()


def linears(model):
    """(module path, parent, key, kind, ConvRot group) of the 72 De-Mix linears."""
    plan = int8_linear.INT8_PLAN
    for i, blk in enumerate(model.bottleneck.blocks):
        b = f"bottleneck.blocks.{i}"
        for tag in ("time_attn", "freq_attn"):
            for key in ("qkv", "out"):
                yield f"{b}.{tag}.attn.{key}", getattr(blk, tag).attn, key, f"{tag[:4]}.{key}", plan[key]
        yield f"{b}.mlp.mlp.0", blk.mlp.mlp, 0, "fc1", plan["fc1"]
        yield f"{b}.mlp.mlp.2", blk.mlp.mlp, 2, "fc2", plan["fc2"]


def get(parent, key):
    return parent[key] if isinstance(key, int) else getattr(parent, key)


def put(parent, key, mod):
    if isinstance(key, int):
        parent[key] = mod
    else:
        setattr(parent, key, mod)


def build(int8: bool, weights=None, fp32=False):
    """A model patched as the server's. With int8, all 72 linears are swapped (FLOAT_MLP_BLOCKS and FLOAT_ATTN are ignored)."""
    os.environ["DEFORMER_INT8"] = "1" if int8 else "0"
    os.environ["DEFORMER_INT8_GPTQ"] = "1" if weights else "0"
    os.environ["DEFORMER_FA2"] = "0" if fp32 else "1"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = not fp32
    keep = int8_linear.FLOAT_MLP_BLOCKS, int8_linear.FLOAT_ATTN
    int8_linear.FLOAT_MLP_BLOCKS = int8_linear.FLOAT_ATTN = frozenset()
    try:
        model = lowmem.make_lowmem(load_model(CKPT, device="cuda"), slot_group=4, int8_weights=weights)
    finally:
        int8_linear.FLOAT_MLP_BLOCKS, int8_linear.FLOAT_ATTN = keep
    if fp32:
        model._body_autocast = types.MethodType(lambda s, x: torch.autocast(x.device.type, enabled=False), model)
    if int8 and not isinstance(model.bottleneck.blocks[0].mlp.mlp[0], int8_linear.Int8Linear):
        sys.exit("int8 is not available: DEFORMER_INT8=1 make download")
    return model


# ---------------------------------------------------------------- collect / solve

def collect(args):
    """Input Hessians X^T X of every De-Mix linear, in ConvRot space, from the app's fp16 path without int8."""
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
    model = build(False)
    hess = {}
    for name, parent, key, _, g in linears(model):
        h = _build_hadamard(g, device="cuda").float() if g else None

        def pre(_mod, inp, name=name, h=h, g=g):
            with torch.autocast("cuda", enabled=False):
                xs = inp[0].detach().reshape(-1, inp[0].shape[-1])
                if name not in hess:
                    hess[name] = torch.zeros(xs.shape[1], xs.shape[1], device="cuda")
                for x in xs.split(32768):                             # fp32 in row chunks, for VRAM
                    x = x.float()
                    if g:
                        x = (x.view(-1, x.shape[1] // g, g) @ h).view(x.shape)
                    hess[name].addmm_(x.T, x)
        get(parent, key).register_forward_pre_hook(pre)
    with torch.no_grad():
        for tag, path in args.songs:
            t0, n = time.time(), 0
            hess.clear()
            for _, x in segments(path, args.starts, model.cfg.segment_samples):
                model(x)
                n += 1
            assert n and len(hess) == 72 and all(h.isfinite().all() for h in hess.values()), path
            torch.save({"n": n, "H": {k: v.cpu() for k, v in hess.items()}}, args.work / f"H_{tag}.pt")
            print(f"{tag}: {n} segments, {time.time() - t0:.0f} s", flush=True)


def gptq(W, H, scale, blocksize=128, damp=0.01):
    """GPTQ codes (act-order, lazy batch updates), symmetric int8 with the per-row scale held fixed."""
    W, H, k = W.clone(), H.clone(), W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = torch.argsort(torch.diag(H), descending=True)
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * torch.diag(H).mean() * torch.eye(k, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    s, Q = scale[:, None], torch.zeros_like(W)
    for a in range(0, k, blocksize):
        b = min(a + blocksize, k)
        W1, Hi = W[:, a:b].clone(), Hinv[a:b, a:b]
        E1 = torch.zeros_like(W1)
        for i in range(b - a):
            w = W1[:, i:i + 1]
            q = (w / s).round().clamp(-127, 127)
            Q[:, a + i:a + i + 1] = q
            e = (w - q * s) / Hi[i, i]
            W1[:, i:] -= e @ Hi[i:i + 1, i:]
            E1[:, i:i + 1] = e
        W[:, b:] -= E1 @ Hinv[a:b, b:]
    return Q[:, torch.argsort(perm)].to(torch.int8)


def solve(args):
    import importlib.metadata
    import comfy_kitchen.backends.cuda as ck
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard, _rotate_weight
    from safetensors.torch import save_file
    sys.path.insert(0, str(ROOT))
    from tasks import CKPT_SHA, sha256
    H, n = None, 0
    for tag in args.tags:
        d = torch.load(args.work / f"H_{tag}.pt", mmap=True)
        n += d["n"]
        H = {k: v.clone() if H is None else H[k] + v for k, v in d["H"].items()}
    out, groups, err_rtn, err_gptq = {}, {}, 0.0, 0.0
    for name, parent, key, _, g in linears(load_model(CKPT, device="cuda")):
        W, Hn = get(parent, key).weight.detach().float(), H[name].cuda()
        Wr = _rotate_weight(W, _build_hadamard(g, device="cuda"), g) if g else W
        scale = Wr.abs().amax(1) / 127
        rtn = (Wr / scale[:, None]).round().to(torch.int8)
        if name.startswith("bottleneck.blocks.0."):                     # same rotation and scale as the kernel's own
            codes, _ = ck.quantize_int8_convrot_weight(W, g) if g else ck.quantize_int8_rowwise(W)
            assert (rtn == codes).float().mean() > 0.999, name
        Q = gptq(Wr, Hn, scale)

        def err(q):                                                     # share of the output energy
            d = Wr - q.float() * scale[:, None]
            return (((d @ Hn) * d).sum() / ((Wr @ Hn) * Wr).sum()).item()
        err_rtn, err_gptq = err_rtn + err(rtn), err_gptq + err(Q)
        out[f"{name}.weight"], out[f"{name}.weight_scale"] = Q.cpu().contiguous(), scale.cpu().contiguous()
        groups[name] = g
    save_file(out, str(args.out), metadata={
        "format": "deformer-int8-w8a8/1",
        "base_checkpoint": "facebook/DeFormer deformer_m.pt",
        "base_checkpoint_sha256": CKPT_SHA,
        "quantization": "GPTQ (act-order, block 128, damp 0.01), symmetric int8 [-127, 127], "
                        "per-output-channel scale = absmax(rotated row)/127 held fixed",
        "convrot_groups": json.dumps(groups),
        "rotation": "comfy-kitchen ConvRot regular Hadamard: weight W h^T per input group (stored rotated), "
                    "activation x h at run time",
        "comfy_kitchen": importlib.metadata.version("comfy-kitchen"),
        "calibration": f"{n} x 4 s segments from {len(args.tags)} songs, fp16 inference path"})
    print(f"{args.out}: {n} segments; weight error {10 * np.log10(err_rtn / err_gptq):.1f} dB below round-to-nearest "
          f"on the calibration inputs\nsha256 {sha256(args.out)}")


# ---------------------------------------------------------------- eval

def matches(spec: str, name: str, kind: str) -> bool:
    here = (f"b{name.split('.')[2]}", kind)
    return any(all(x in here for x in term.split("@")) for term in spec.split("+"))


def build_variant(variant: str):
    src, _, opt = variant.partition(":")
    if src == "fp16":
        return build(False)
    mode, _, spec = opt.partition("=")
    if opt and (mode not in ("float", "only") or not spec):
        sys.exit(f"{variant}: expected :float=SPEC or :only=SPEC")
    weights = None if src == "rtn" else APP_WEIGHTS if src == "app" else Path(src)
    if weights and not weights.exists():
        sys.exit(f"{weights} not found")
    model = build(True, weights)
    if not opt:
        mode, spec = "float", "+".join([f"{k}@b{i}" for i in int8_linear.FLOAT_MLP_BLOCKS for k in ("fc1", "fc2")]
                                       + [f"{axis}.{k}" for k in int8_linear.FLOAT_ATTN for axis in ("time", "freq")]) or "none"
    fp = {name: (get(p, k), p[1] if kind == "fc2" else None) for name, p, k, kind, _ in linears(build(False))}
    n = 0
    for name, parent, key, kind, _ in list(linears(model)):
        if matches(spec, name, kind) == (mode == "float"):              # back to fp16
            put(parent, key, fp[name][0])
            if kind == "fc2":
                parent[1] = fp[name][1]                                 # the exact GELU int8 had folded into fc2
        else:
            n += 1
    print(f"{variant}: {n} linears in int8", flush=True)
    return model


def evaluate(args):
    db = lambda r, e: 10 * np.log10(r / e)
    ref, snr = {}, {}
    seg = None
    for variant in ["fp32", *args.variants]:
        t0 = time.time()
        model = build(False, fp32=True) if variant == "fp32" else build_variant(variant)
        seg = model.cfg.segment_samples
        with torch.no_grad():
            for tag, path in args.songs:
                for t, x in segments(path, args.starts, seg):
                    y = model(x).float()[0]
                    assert y.isfinite().all(), (variant, tag, t)
                    if variant == "fp32":
                        ref[tag, t] = y.cpu()
                    else:
                        r = ref[tag, t].cuda()
                        snr.setdefault(variant, {})[tag, t] = db(r.double().pow(2).sum().item(),
                                                                 (y - r).double().pow(2).sum().item())
        print(f"{variant}: {time.time() - t0:.0f} s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    tags, base = [t for t, _ in args.songs], snr[args.variants[0]]
    width = max(map(len, args.variants))
    print(f"\nSNR vs fp32, dB, mean of segments\n{'':{width}}", *(f"{t:>8s}" for t in tags), f"  minus {args.variants[0]}")
    for v in args.variants:
        d = np.array([snr[v][k] - base[k] for k in base])
        row = [f"{np.mean([s for (tag, _), s in snr[v].items() if tag == t]):8.1f}" for t in tags]
        se = d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        print(f"{v:{width}}", *row, "" if v == args.variants[0] else
              f"  {d.mean():+.2f} ± {se:.2f} ({(d > 0).sum()} of {len(d)} better)")


def main():
    def song(s):
        tag, sep, path = s.partition("=")
        if not sep or not Path(path).is_file():
            raise argparse.ArgumentTypeError(f"{s!r}: expected NAME=AUDIO_FILE")
        return tag, path
    secs = lambda s: [int(x) for x in s.split(",")]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=ROOT / "checkpoints" / "gptq-work", help="where the Hessians go")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("songs", nargs="+", type=song, metavar="NAME=AUDIO")
    p.add_argument("--starts", type=secs, default=CAL_STARTS, help="segment starts in seconds, comma separated")
    p.set_defaults(run=collect)
    p = sub.add_parser("solve")
    p.add_argument("out", type=Path)
    p.add_argument("tags", nargs="+", metavar="NAME")
    p.set_defaults(run=solve)
    p = sub.add_parser("eval")
    p.add_argument("variants", nargs="+", metavar="VARIANT")
    p.add_argument("-s", "--songs", nargs="+", type=song, required=True, metavar="NAME=AUDIO")
    p.add_argument("--starts", type=secs, default=EVAL_STARTS, help="segment starts in seconds, comma separated")
    p.set_defaults(run=evaluate)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
