#!/usr/bin/env python3
"""FASTHARD conformance sweep — the jit engine (`jaxtari/jaxtari/fast/`) vs xitari.

For each ROM: the FASTHARD boot driver (`jaxtari.fast.boot`, with xitari's
construction probe, 60 NOOP + 4 RESET, the conformance RomSettings of
`tools/jaxtari_dump.py`) from the state `console_reset` leaves, then the env
steps of `tools/breakout_video/output/breakout_random_actions.txt` through the
jitted FASTHARD `env_step`. Compared per frame with the xitari reference
(`tools/trace_dump`, as `tools/rom_sweep/sweep_jaxtari.py`): RAM over
`--ram-frames` (30) and the cropped screen over `--screen-frames` (60).
No eager stepping at all, so one ROM takes compile time + seconds.

Output: a JSON line per ROM on stdout and, with `--out`, a markdown table
rewritten after every ROM.

Usage (cluster / second machine; NOT the whole set on the laptop):
    JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard_sweep.py \\
        [--games pong seaquest ...] [--ram-frames 30] [--screen-frames 60] \\
        [--out results_fasthard.md]
ROMs run one after another in this process (one JAX runtime); to parallelise,
start several processes with disjoint `--games` lists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "jaxtari"))
sys.path.insert(0, str(REPO / "tools" / "rom_sweep"))

import numpy as np  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxtari.console import console_reset, initial_console  # noqa: E402
from jaxtari.fast import (  # noqa: E402
    EnvConfig, boot, from_console, make_env_step, make_frame, make_step)
from jaxtari.fast import reference as R  # noqa: E402

ROMS = REPO / "tools" / "rom_sweep" / "roms"
NAMES = (REPO / "tools" / "rom_sweep" / "rom_names.txt").read_text().split()


def xitari_frames(rom: Path, n: int, screen: bool):
    import sweep_jaxtari  # noqa: PLC0415  (tools/rom_sweep; trace_dump wrapper)
    return sweep_jaxtari._xitari_frames(rom, n, screen)


def fast_frames(game: str, n: int):
    """FASTHARD per-env-step RAM [n,128] and cropped screens [n,h,160]."""
    rom = R.rom_bytes(game)
    con = console_reset(initial_console(jnp.asarray(rom)))
    kind = int(con.bus.cart.kind)
    template = from_console(con)
    cfg = EnvConfig.from_settings(R.settings_for(game))
    step = make_step(np.asarray(con.bus.cart.rom, np.uint8), kind)
    frame = make_frame(step)
    t0 = time.time()
    S = boot(template, cfg, jax.jit(frame), 60, 4, construction_probe=True)
    t_boot = time.time() - t0
    env_step = make_env_step(frame, cfg)
    acts = jnp.asarray(R.load_actions()[:n], jnp.int32)
    ys, h = int(S.y_start_row), int(S.screen_height_rows)

    def body(s, a):
        s = env_step(s, a)
        scr = jax.lax.dynamic_slice_in_dim(s.framebuffer, ys, h, axis=0)
        return s, (s.ram, scr, s.pw_overflow)

    t0 = time.time()
    _, (ram, scr, over) = jax.jit(lambda s: jax.lax.scan(body, s, acts))(S)
    ram, scr = np.asarray(ram), np.asarray(scr)
    t_run = time.time() - t0
    return ram, scr, bool(np.asarray(over).any()), t_boot, t_run


def compare(xi, fx):
    m = min(len(xi), len(fx))
    if m == 0:
        return dict(max=-1, total=-1, first=-1, worst="NO FRAMES")
    mx = tot = 0
    first = -1
    worst = "—"
    for i in range(m):
        if xi[i].shape != fx[i].shape:
            return dict(max=-2, total=-2, first=i + 1,
                        worst=f"shape {xi[i].shape} vs {fx[i].shape}")
        d = xi[i] != fx[i]
        nd = int(d.sum())
        tot += nd
        if nd and first < 0:
            first = i + 1
        if nd > mx:
            mx = nd
            if d.ndim == 2:
                rows = np.where(d.any(axis=1))[0]
                worst = f"rows {rows.min()}-{rows.max()}"
            else:
                worst = "$" + ",$".join(f"{o:02x}" for o in np.where(d)[0][:8].tolist())
    return dict(max=mx, total=tot, first=first, worst=worst)


def write_table(out: Path, results: dict, args):
    ram_ok = sum(1 for r in results.values() if r["ram"]["max"] == 0)
    scr_ok = sum(1 for r in results.values() if r["screen"]["max"] == 0)
    lines = [
        "# FASTHARD sweep — jit engine vs xitari",
        "",
        f"`tools/fasthard_sweep.py`: FASTHARD boot (construction probe, 60 NOOP + 4 RESET) "
        f"+ env steps of breakout_random_actions; RAM {args.ram_frames} frames, screen "
        f"{args.screen_frames} frames vs xitari `trace_dump`.",
        "",
        f"**RAM bit-exact: {ram_ok}/{len(results)}; screen pixel-exact: {scr_ok}/{len(results)}.**",
        "",
        "| game | RAM max b/f | RAM first div | screen max px/f | screen first div | "
        "worst | boot s | run s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in NAMES:
        if g not in results:
            continue
        r = results[g]
        ra, sc = r["ram"], r["screen"]
        lines.append(
            f"| {g} | {ra['max']} | {ra['first'] if ra['first'] > 0 else '—'} | "
            f"{sc['max']} | {sc['first'] if sc['first'] > 0 else '—'} | "
            f"{sc['worst'] if sc['max'] else ra['worst'] if ra['max'] else '—'} | "
            f"{r['t_boot']:.0f} | {r['t_run']:.0f} |")
    out.write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", nargs="*", default=None)
    p.add_argument("--ram-frames", type=int, default=30)
    p.add_argument("--screen-frames", type=int, default=60)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    games = args.games or NAMES
    n = max(args.ram_frames, args.screen_frames)
    results = {}
    for g in games:
        rom = ROMS / f"{g}.bin"
        if not rom.exists():
            print(json.dumps({"game": g, "error": "ROM missing"}), flush=True)
            continue
        try:
            ram, scr, over, t_boot, t_run = fast_frames(g, n)
            xr = xitari_frames(rom, args.ram_frames, screen=False)
            xs = xitari_frames(rom, args.screen_frames, screen=True)
            res = dict(ram=compare(xr, list(ram[:args.ram_frames])),
                       screen=compare(xs, list(scr[:args.screen_frames])),
                       overflow=over, t_boot=t_boot, t_run=t_run)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"game": g, "error": repr(e)}), flush=True)
            continue
        results[g] = res
        print(json.dumps({"game": g, **res}), flush=True)
        if args.out is not None:
            write_table(args.out, results, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
