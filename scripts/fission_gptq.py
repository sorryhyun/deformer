"""GPTQ calibration and evaluation of Stem Fission v1-Large's int8 linears (app/fission.py). Needs the `int8` group and a GPU.

    P=.venv/bin/python
    $P scripts/fission_gptq.py collect a=song1.webm b=song2.flac     # per-song Hessians -> WORK/F_a.pt, F_b.pt (0.8 GB each)
    $P scripts/fission_gptq.py solve new.safetensors a b             # GPTQ on the sum of those songs' Hessians
    $P scripts/fission_gptq.py eval rtn new.safetensors fp16 -s a=song1.webm c=song3.webm

`eval` prints each variant's SNR per stem against an fp32 pass (10 GB of VRAM; kept in WORK for the next run with the same
songs and starts) and the paired difference from the first variant. A variant is `rtn` (round-to-nearest), `fp16` (no int8)
or a safetensors file. The default calibration and evaluation starts do not overlap; keep a song or two out of the calibration.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "scripts"), str(ROOT)]

import numpy as np
import torch

import fission
from int8_gptq import gptq, load_audio

SR = fission.SAMPLE_RATE
SEG = 8 * SR                                       # one chunk of upstream's
CAL_STARTS = [8, 32, 56, 80, 104, 116]             # seconds
EVAL_STARTS = [20, 44, 68, 92, 128]


def segments(path, starts):
    wav = load_audio(path)
    for t in starts:
        x = wav[:, t * SR:t * SR + SEG]
        if x.shape[1] < SEG or x.square().mean().sqrt() < 1e-3:
            print(f"  {Path(path).name}: skipping {t} s (past the end or silent)", flush=True)
            continue
        yield t, x.cuda()


def collect(args):
    """X^T X of every int8 linear's input, in ConvRot space, from the app's fp16 path without int8."""
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard
    model = fission._load("v1-Large", "cuda", compiled=False, int8=False)
    model.passes = fission_passes()
    h, hess = _build_hadamard(256, device="cuda").float(), {}
    for name, lin in fission.linears(model.separators):
        def pre(_mod, inp, name=name):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            if name not in hess:
                hess[name] = torch.zeros(x.shape[1], x.shape[1], device="cuda")
            for y in x.split(65536):                                  # fp32 in row chunks, for VRAM
                y = (y.float().view(-1, x.shape[1] // 256, 256) @ h).view(y.shape)
                hess[name].addmm_(y.T, y)
        lin.register_forward_pre_hook(pre)
    with torch.inference_mode():
        for tag, path in args.songs:
            t0, n = time.time(), 0
            hess.clear()
            for _, x in segments(path, args.starts):
                model._separate_chunk(x)
                n += 1
            assert n and len(hess) == 144 and all(v.isfinite().all() for v in hess.values()), path
            torch.save({"n": n, "H": {k: v.cpu() for k, v in hess.items()}}, args.work / f"F_{tag}.pt")
            print(f"{tag}: {n} segments, {time.time() - t0:.0f} s", flush=True)


def fission_passes() -> int:
    from stem_fission.pipeline import QUALITY
    return QUALITY[fission.QUALITY][0]


def solve(args):
    import comfy_kitchen.backends.cuda as ck
    from comfy_kitchen.backends.eager.convrot_w4a4 import _build_hadamard, _rotate_weight
    from safetensors.torch import save_file
    from tasks import FISSION_SHA, FISSION_WEIGHTS_REV, sha256
    H, n = None, 0
    for tag in args.tags:
        d = torch.load(args.work / f"F_{tag}.pt", mmap=True)
        n += d["n"]
        H = {k: v.clone() if H is None else H[k] + v for k, v in d["H"].items()}
    # the fp32 weights of the checkpoints, not the fp16 ones the app loads
    sys.path.append(str(fission.SOURCE))
    from stem_fission import StemSeparator
    model = StemSeparator.from_pretrained("v1-Large", device="cpu", dtype=torch.float32, weights_dir=fission.WEIGHTS)
    out, err = {}, {}
    h = _build_hadamard(256, device="cuda")
    for i, (name, lin) in enumerate(fission.linears(model.separators)):
        W, Hn = lin.weight.detach().float().cuda(), H[name].cuda()
        Wr = _rotate_weight(W, h, 256)
        scale = Wr.abs().amax(1) / 127
        rtn = (Wr / scale[:, None]).round().to(torch.int8)
        if i < 3:                                                      # same rotation and scale as the kernel's own
            assert (rtn == ck.quantize_int8_convrot_weight(W, 256)[0]).float().mean() > 0.999, name
        Q = gptq(Wr, Hn, scale)
        for k, q in (("rtn", rtn), ("gptq", Q)):                       # share of the output energy
            d = Wr - q.float() * scale[:, None]
            err.setdefault((name.split(".")[-1], k), []).append((((d @ Hn) * d).sum() / ((Wr @ Hn) * Wr).sum()).item())
        out[f"{name}.weight"], out[f"{name}.weight_scale"] = Q.cpu().contiguous(), scale.cpu().contiguous()
    files = [f for f in FISSION_SHA if "-v1-Large-" in f and "encoder" not in f and "dereverb" not in f]
    save_file(out, str(args.out), metadata={
        "format": "stem-fission-int8-w8a8/1",
        "base_checkpoint": f"facebook/stem-fission@{FISSION_WEIGHTS_REV} {' '.join(files)}",
        "base_checkpoint_sha256": " ".join(FISSION_SHA[f] for f in files),
        "quantization": "GPTQ (act-order, block 128, damp 0.01), symmetric int8 [-127, 127], "
                        "per-output-channel scale = absmax(rotated row)/127 held fixed",
        "convrot_group": "256",
        "rotation": "comfy-kitchen ConvRot regular Hadamard: weight W h^T per input group (stored rotated), "
                    "activation x h at run time",
        "comfy_kitchen": importlib.metadata.version("comfy-kitchen"),
        "calibration": f"{n} x 8 s segments from {len(args.tags)} songs, fp16 inference path, one refinement pass"})
    for kind in ("qkv", "fc1", "fc2"):
        a, b = (np.array(err[kind, k]) for k in ("rtn", "gptq"))
        print(f"{kind}: weight error {10 * np.log10(a.sum() / b.sum()):.1f} dB below round-to-nearest on the calibration inputs")
    print(f"{args.out}: {len(out) // 2} linears, {n} segments\nsha256 {sha256(args.out)}")


def evaluate(args):
    names = ["vocals", "drums", "bass", "other"]
    key = hashlib.sha1(repr([(t, str(p), args.starts) for t, p in args.songs]).encode()).hexdigest()[:10]
    cache, segs = args.work / f"fp32_{key}.pt", [((tag, t), x) for tag, path in args.songs for t, x in segments(path, args.starts)]
    snr = {}
    ref = torch.load(cache) if cache.exists() else None
    for v in ["fp32", *args.variants]:
        t0 = time.time()
        if v == "fp32":
            if ref is not None:
                continue
            sys.path.append(str(fission.SOURCE))
            from stem_fission import StemSeparator
            model = StemSeparator.from_pretrained("v1-Large", device="cuda", dtype=torch.float32, weights_dir=fission.WEIGHTS)
        else:
            if v not in ("rtn", "fp16") and not Path(v).is_file():
                sys.exit(f"{v} not found")
            model = fission._load("v1-Large", "cuda", True, v != "fp16", None if v == "rtn" else Path(v))
        model.passes, outs = fission_passes(), {}
        with torch.inference_mode():
            for k, x in segs:
                y = model._separate_chunk(x)
                y = torch.cat((y, (x - y.sum(0))[None]))
                assert y.isfinite().all(), (v, k)
                if v == "fp32":
                    outs[k] = y.cpu()
                    continue
                r = ref[k].cuda().double()
                p, e = r.square().sum((1, 2)), (y - r).square().sum((1, 2))
                loud = p > x.double().square().sum() * 1e-4            # a stem 40 dB below the mix: SNR means little
                snr.setdefault(v, {})[k] = torch.where(loud, 10 * torch.log10(p / e), torch.nan).cpu().numpy()
        if v == "fp32":
            ref = outs
            torch.save(ref, cache)
        print(f"{v}: {time.time() - t0:.0f} s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    width = max(len(Path(v).name) for v in args.variants)
    for label, tags in [("all songs", [t for t, _ in args.songs]), *((t, [t]) for t, _ in args.songs)]:
        print(f"\n{label}: SNR vs fp32, dB, mean (worst) of segments")
        base = np.stack([s for (t, _), s in snr[args.variants[0]].items() if t in tags])
        for v in args.variants:
            a = np.stack([s for (t, _), s in snr[v].items() if t in tags])
            row = "  ".join(f"{n} {np.nanmean(c):5.1f} ({np.nanmin(c):4.1f})" if np.isfinite(c).any() else f"{n}      -      "
                            for n, c in zip(names, a.T))
            d = np.nanmean(a - base, 1)
            print(f"  {Path(v).name:{width}}  {row}", "" if v == args.variants[0] else
                  f"  {d.mean():+.2f} ± {d.std(ddof=1) / len(d) ** .5:.2f} ({(d > 0).sum()} of {len(d)} better)")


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
