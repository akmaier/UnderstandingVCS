"""Boundary rollouts on the full-system kernel (todo.md 6.4): the section-5 flip runs of
the section-1 scenes (`results/p1_gradcal/boundary/<scene>_sflips.req`, written by
tools/p1_gradient_calibration/shadow_run.py) through `kernel.make_kernel_rollout`, compared
with jutari's `flip_runs.jl` output (`<scene>_sflips.bin`): RAM after every frame and the
screen-changed flag of every flip run, plus wall times.

Per scene: the booted state (tools/fasthard/states) plays the action stream to f* (XLA
batched engine); the unflipped run is stepped frame by frame from there to keep a snapshot
at every frame boundary (its RAM must equal the recording, its frame ends the request's).
Each decision (instruction i, kind, value) becomes one kernel lane that starts at the
boundary of the frame containing i, flips instruction i - (frame start) and runs to H_max.

  python tools/fasthard/pallas_full/boundary_gpu.py --root results/p1_gradcal --compiled \
      --out tools/fasthard/results/boundary_gpu.json
  (CPU smoke test: --scenes pong_f120 --max-dec 6 --hmax 4, interpret mode)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

if "--compiled" not in sys.argv:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools" / "p1_gradient_calibration"))

import numpy as np  # noqa: E402

from common import load_state  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxtari.fast import reference as R  # noqa: E402
from jaxtari.fast.batch import make_batched_rollout  # noqa: E402
import kernel as K  # noqa: E402


def read_req(path):
    raw = Path(path).read_bytes()
    a = np.frombuffer(raw, "<i4")
    hmax = int(a[0])
    fe = a[1:1 + hmax].astype(np.int64)
    n = int(a[1 + hmax])
    off = (2 + hmax) * 4
    dec = []
    for _ in range(n):
        v = np.frombuffer(raw[off:off + 36], "<i4")
        dec.append((int(v[0]), int(v[1]), int(v[2])))
        off += 36 + 128
    return hmax, fe, np.asarray(dec, np.int64).reshape(-1, 3)


def load_flips(path):
    raw = Path(path).read_bytes()
    hmax, n = (int(v) for v in np.frombuffer(raw[:8], np.int32))
    off = 8
    base = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
    off += hmax * 128
    ram = np.empty((n, hmax, 128), np.uint8)
    vis = np.empty((n, hmax), np.uint8)
    for k in range(n):
        ram[k] = np.frombuffer(raw[off:off + hmax * 128], np.uint8).reshape(hmax, 128)
        off += hmax * 128
        vis[k] = np.frombuffer(raw[off:off + hmax], np.uint8)
        off += hmax
    return base, ram, vis


def digest(ram, vis):
    """Digest of one flip run: RAM after every frame [H, 128] and screen-changed flags [H]."""
    import hashlib  # noqa: PLC0415
    h = hashlib.blake2b(np.asarray(ram, np.uint8).tobytes(), digest_size=8)
    h.update(np.asarray(vis, np.uint8).tobytes())
    return int.from_bytes(h.digest(), "little") & 0x7FFFFFFFFFFFFFFF


def make_meta(root, scene, hmax=64):
    """<root>/boundary/<scene>_gpumeta.npz: what the GPU run needs instead of the scene
    recording (ROM bytes) and the jutari flip binaries (GBs): frame ends, recorded RAM per
    frame, jutari's unflipped RAM, and a digest of every jutari flip run."""
    B = Path(root) / "boundary"
    jb, jram, jvis = load_flips(B / f"{scene}_sflips.bin")
    rec = np.load(Path(root) / "scenes" / f"{scene}.npz")
    fe = np.asarray(rec["frame_end"][:hmax], np.int64)
    rec_ram = np.stack([rec["ram"][e - 1] for e in fe]).astype(np.uint8)
    dig = np.array([digest(jram[k, :hmax], jvis[k, :hmax].astype(bool)) for k in range(len(jram))],
                   np.int64)
    np.savez(B / f"{scene}_gpumeta.npz", frame_end=fe, rec_ram=rec_ram, jutari_base=jb[:hmax],
             digest=dig)


def jutari_seconds(root, scene):
    log = Path(root) / "logs" / f"shadow_{scene}.log"
    if not log.exists():
        return None
    m = re.search(r"flip runs x <= \d+ frames in ([\d.]+) s", log.read_text())
    return float(m.group(1)) if m else None


def scene_run(root, scene, hmax_req, lpb, compiled, max_dec, cp, chunk=4096, rolls=None):
    game, fstar = re.match(r"(.+)_f(\d+)$", scene).groups()
    fstar = int(fstar)
    B = Path(root) / "boundary"
    hmax, fe, dec = read_req(B / f"{scene}_sflips.req")
    hmax = min(hmax, hmax_req)
    fe = fe[:hmax]
    dec = dec[dec[:, 0] < fe[-1]]
    meta = np.load(B / f"{scene}_gpumeta.npz")
    keep = np.arange(len(dec)) if max_dec is None else np.linspace(0, len(dec) - 1, min(max_dec, len(dec))).astype(int)
    dec_k = dec[keep]
    S0, rom, kind, cfg = load_state(game)
    rollx = jax.jit(make_batched_rollout(rom, kind, cfg, mode="fb"))      # states keep framebuffers
    acts = jnp.asarray(np.asarray(R.load_actions()[:fstar], np.int32)[None])
    S = rollx(jax.tree_util.tree_map(lambda x: x[None], S0), acts)["state"]
    # unflipped run frame by frame: boundary snapshots, RAM, hashes, frame ends
    snaps, bram, bhash, bn = [], [], [], []
    noop = jnp.zeros((1, 1), jnp.int32)
    for _ in range(hmax):
        snaps.append(S)
        o = rollx(S, noop)
        S = o["state"]
        bram.append(np.asarray(o["ram"][0, 0]))
        bhash.append(np.asarray(o["screen_hash"][0, 0]))
        bn.append(int(o["instructions"][0, 0]))
    bram, bhash = np.stack(bram), np.stack(bhash)
    fe_fast = np.cumsum(bn)
    base_ok = bool(np.array_equal(fe_fast, fe) and np.array_equal(bram, meta["rec_ram"][:hmax])
                   and np.array_equal(bram, meta["jutari_base"][:hmax]))
    full_h = hmax == len(meta["frame_end"])
    # flip lanes
    hf = np.searchsorted(fe, dec_k[:, 0], side="right")                 # frame of i
    start_i = np.where(hf > 0, fe[np.maximum(hf - 1, 0)], 0)
    F = len(dec_k)
    # fixed-size chunks of lanes (padded with horizon-0 lanes): one compile per game
    C = chunk if max_dec is None else -(-F // lpb) * lpb     # fixed shape (tests: small)
    key = (game, C, hmax)
    if rolls is None:
        rolls = {}
    if key not in rolls:
        rolls[key] = jax.jit(K.make_kernel_rollout(rom, kind, cfg, mode="hash", lanes_per_block=lpb,
                                                   interpret=not compiled, compiler_params=cp))
    roll = rolls[key]
    snapS = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *snaps)
    acts0 = jnp.zeros((C, hmax), jnp.int32)
    kram = np.zeros((F, hmax, 128), np.uint8)
    khash = np.zeros((F, hmax, 2), np.uint32)
    n_instr, first, wall = 0, 0.0, 0.0
    for c0 in range(0, F, C):
        sl = slice(c0, min(c0 + C, F))
        m = sl.stop - sl.start
        pad = C - m
        idx = np.concatenate([hf[sl], np.zeros(pad, np.int64)])
        SB = jax.tree_util.tree_map(lambda x: x[jnp.asarray(idx)], snapS)
        hz = jnp.asarray(np.concatenate([hmax - hf[sl], np.zeros(pad, np.int64)]).astype(np.int32))
        flips = tuple(jnp.asarray(np.concatenate([x[sl], np.zeros(pad, np.int64)]).astype(np.int32))
                      for x in (dec_k[:, 1], dec_k[:, 2], dec_k[:, 0] - start_i))
        t = time.time()
        out = roll(SB, acts0, horizon=hz, flips=flips)
        jax.block_until_ready(out["ram"])
        dt = time.time() - t
        if c0 == 0 and compiled:            # first call may include the compile: time it again
            first = dt
            t = time.time()
            out = roll(SB, acts0, horizon=hz, flips=flips)
            jax.block_until_ready(out["ram"])
            dt = time.time() - t
        wall += dt
        kram[sl] = np.asarray(out["ram"])[:m]
        khash[sl] = np.asarray(out["screen_hash"])[:m]
        n_instr += int(np.asarray(out["instructions"])[:m].sum())
    if not compiled:
        first, wall = wall, None
    bad = 0
    for j, k in enumerate(keep):
        h0 = int(hf[j])
        full = np.concatenate([bram[:h0], kram[j, :hmax - h0]])
        ch = np.concatenate([np.zeros(h0, bool), np.any(khash[j, :hmax - h0] != bhash[h0:], axis=1)])
        if full_h:
            bad += digest(full, ch) != int(meta["digest"][k])
    return dict(scene=scene, hmax=hmax, decisions=int(len(dec)), run=F, base_ok=base_ok,
                identical_to_jutari=(F - bad) if full_h else None, kernel_first_s=round(first, 2),
                kernel_wall_s=None if wall is None else round(wall, 3), instr=n_instr,
                jutari_s=jutari_seconds(root, scene))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-meta", action="store_true",
                    help="write <scene>_gpumeta.npz (local; needs the scenes and the jutari .bin)")
    ap.add_argument("--root", default=str(REPO / "results" / "p1_gradcal"))
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--games", nargs="*", default=None, help="only the scenes of these games")
    ap.add_argument("--chunk", type=int, default=4096, help="lanes per kernel call")
    ap.add_argument("--hmax", type=int, default=64)
    ap.add_argument("--lanes-per-block", type=int, default=32)
    ap.add_argument("--max-dec", type=int, default=None)
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cp = None
    if a.compiled:
        from jax.experimental.pallas import triton as plgpu  # noqa: PLC0415
        cp = plgpu.CompilerParams(num_warps=a.warps, num_stages=1)
    scenes = a.scenes or sorted(p.name[:-len("_sflips.req")]
                                for p in (Path(a.root) / "boundary").glob("*_sflips.req"))
    if a.games:
        scenes = [s for s in scenes if re.match(r"(.+)_f\d+$", s).group(1) in a.games]
    if a.make_meta:
        for s in scenes:
            make_meta(a.root, s, a.hmax)
            print(f"{s}: meta written", flush=True)
        return
    res, rolls = [], {}
    for s in scenes:
        r = scene_run(a.root, s, a.hmax, a.lanes_per_block, a.compiled, a.max_dec, cp, a.chunk, rolls)
        res.append(r)
        print(json.dumps(r), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
