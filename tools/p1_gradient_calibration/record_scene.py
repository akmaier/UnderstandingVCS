"""Record full-system SOFT-STE replay traces for the Paper-1 gradient-calibration study.

For one game: boot exactly as the conformance harness (60 NOOP + 4 RESET, the
per-ROM RomSettings of tools/jaxtari_dump.py), play the fixed action stream
`breakout_random_actions.txt` up to each scene frame f*, then hold NOOP for
H_max frames while recording, per CPU instruction, the data the soft handlers
need from the hard machine (`jaxtari.diff.soft_replay.record_soft_trace`'s
format) plus the instruction index at which every frame ends.

The NOOP frames replicate `StellaEnvironment.step(NOOP)` minus its terminal
short-circuit (the console is stepped instruction by instruction until the TIA
frame counter advances or xitari's 25,000-instruction budget is spent, as in
`run_until_frame`), so a scene stays emulated even if the game reports game
over. The jutari intervention runner (intervene.jl) does the same.

Writes <out>/<game>_f<f*>.npz with the trace arrays, `frame_end` (instruction
count after each NOOP frame), the soft initial state and ROM, and `ram0`.

  jaxtari/.venv/bin/python tools/p1_gradient_calibration/record_scene.py \
      --game pong --scenes 120,240,360 --hmax 64 --out results/p1_gradcal/scenes
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                           + " --xla_cpu_multi_thread_eigen=false").strip()
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "jaxtari"))

import jaxtari_dump  # noqa: E402  (per-ROM RomSettings map of the conformance harness)
from jaxtari.diff.soft_system import _hard_step_record, soft_system_init  # noqa: E402
from jaxtari.env.stella_environment import StellaEnvironment  # noqa: E402
from jaxtari.io.action import Action, apply_action  # noqa: E402

ROMS = REPO / "tools" / "rom_sweep" / "roms"
ACTIONS = REPO / "tools" / "breakout_video" / "output" / "breakout_random_actions.txt"
UPDATE_BUDGET = 25000          # xitari m6502().execute(25000), as run_until_frame
REG_KEYS = ("A", "X", "Y", "SP", "PC", "P", "cycles")


def apply_noop(env: StellaEnvironment) -> None:
    """The pre-frame part of `StellaEnvironment.step(NOOP)`."""
    s = env._settings
    paddles = s.uses_paddles()
    if paddles:
        env._apply_paddle_action(int(Action.NOOP))
    env._console = apply_action(
        env._console, int(Action.NOOP),
        player=getattr(s, "agent_player", lambda: 0)(),
        paddle_mode=paddles,
        swap_paddles=s.swap_paddles() if paddles else False)


def record_noop_frames(env: StellaEnvironment, n_frames: int):
    """Hold NOOP for `n_frames` frames, recording every instruction.
    Returns (dict of per-instruction arrays, frame_end indices)."""
    keys = ("kind", "bank", "slices", "io_addr", "io_val", "io_valid", "ram") + REG_KEYS
    chunks = {k: [] for k in keys}       # one compact array per frame (bounded Python memory)
    frame_end, n = [], 0
    for _ in range(n_frames):
        apply_noop(env)
        con = env._console
        tia = con.bus.tia
        if tia.buffer_swap_pending:      # run_until_frame's startFrame() swap (pixels only)
            con = con._replace(bus=con.bus._replace(tia=tia._replace(
                framebuffer=tia.framebuffer_prev, framebuffer_prev=tia.framebuffer,
                buffer_swap_pending=False)))
        start = int(con.bus.tia.frame)
        cols = {k: [] for k in keys}
        for _ in range(UPDATE_BUDGET):
            con, r = _hard_step_record(con)
            for k in ("kind", "bank", "slices", "io_addr", "io_val", "io_valid"):
                cols[k].append(r[k])
            h = r["hard"]
            for k in REG_KEYS:
                cols[k].append(h[k])
            cols["ram"].append(np.asarray(h["ram"], np.uint8))
            if int(con.bus.tia.frame) != start:
                break
        env._console = con
        for k in keys:
            chunks[k].append(np.asarray(cols[k], np.uint8 if k == "ram" else np.float32))
        n += len(cols["kind"])
        frame_end.append(n)
    arr = {k: np.concatenate(v).astype(np.float32) for k, v in chunks.items()}
    return arr, np.asarray(frame_end, np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--scenes", default="120,240,360",
                    help="scene frames f* (env steps of the action stream after boot)")
    ap.add_argument("--hmax", type=int, default=64)
    ap.add_argument("--out", type=Path, default=REPO / "results/p1_gradcal/scenes")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rom_path = ROMS / f"{a.game}.bin"
    rom = np.frombuffer(rom_path.read_bytes(), dtype=np.uint8)
    env = StellaEnvironment(rom, jaxtari_dump._settings_for_rom(rom_path))
    env.reset(boot_noop_steps=60, boot_reset_steps=4)
    actions = jaxtari_dump._load_actions(ACTIONS)
    done = 0
    for fstar in sorted(int(s) for s in a.scenes.split(",")):
        t0 = time.time()
        for act in actions[done:fstar]:
            env.step(int(act))
        done = fstar
        terminal_at_fstar = bool(env._terminal)
        scene = copy.deepcopy(env)              # recording mutates the cart; keep env intact
        state, bus = soft_system_init(scene._console)
        ram0 = np.asarray(scene.get_ram(), np.uint8)
        t1 = time.time()
        arr, frame_end = record_noop_frames(scene, a.hmax)
        rec_s = time.time() - t1
        p = arr["P"].astype(np.int64)
        arr.update(P_N=((p >> 7) & 1).astype(np.float32), P_Z=((p >> 1) & 1).astype(np.float32),
                   P_C=(p & 1).astype(np.float32), P_V=((p >> 6) & 1).astype(np.float32))
        init = {f"init_{k}": np.float32(getattr(state, k)) for k in state._fields}
        out = a.out / f"{a.game}_f{fstar}.npz"
        np.savez_compressed(out, **arr, frame_end=frame_end, ram0=ram0,
                            rom=np.asarray(bus.rom, np.float32), **init,
                            fstar=fstar, terminal_at_fstar=terminal_at_fstar)
        print(f"{a.game} f*={fstar}: {len(arr['kind'])} instr over {a.hmax} frames, "
              f"record {rec_s:.0f}s ({len(arr['kind'])/rec_s:.0f} instr/s), "
              f"total {time.time()-t0:.0f}s, terminal_at_f*={terminal_at_fstar} -> {out.name}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
