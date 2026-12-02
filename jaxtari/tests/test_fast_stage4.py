"""FASTHARD stage 4 — the batched engine (`fast/batch.py`) and the flip API.

0. `test_micro_cpu_per_instruction` — the stage-4 micro-op CPU
   (`make_step(cpu="micro")`) vs the stage 1-3 switch CPU (itself bit-exact to
   the eager machine per instruction): 20,000 instructions on the 10 stage-3
   games (all mappers), every register / RAM / timing / mapper / TIA field.
1. `test_batched_per_frame` — the batched engine at B=1 (mode fb, recording
   the framebuffers) vs the eager env steps of the stage-3 test: RAM, the full
   312x160 framebuffer and framebuffer_prev after every one of 60 env steps.
2. `test_batched_equals_single` — B=8 lanes with different action streams and
   RAM perturbations, render chunk 3 (so the line-render compaction loop runs
   several chunks), mode fb and mode hash (3 steps per loop iteration, no
   device conds), vs 8 separate runs of the stage-3
   `env_step` (`lax.scan`, one lane each): RAM per frame, framebuffers, the
   per-frame screen hash recomputed from the stage-3 framebuffer, and the
   instruction count per frame.

Uses the eager caches of `jaxtari.fast.reference` (see test_fast_stage3.py).
Run serially: `.venv/bin/python -m pytest -n 0 tests/test_fast_stage4.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jaxtari.fast import EnvConfig, from_console, make_env_step, make_frame, make_step
from jaxtari.fast import reference as R
from jaxtari.fast.batch import make_batched_rollout, row_hash, screen_hash

N_STEPS = 60
BATCH_GAMES = ("pong", "breakout", "seaquest", "pitfall", "qbert", "montezuma_revenge",
               "robotank", "elevator_action")


def _need_rom(game):
    if not (R.ROMS / f"{game}.bin").exists():
        pytest.skip(f"ROM {game}.bin not present (untracked)")


def _setup(game):
    _need_rom(game)
    ref = R.load(game, N_STEPS)
    con = ref["console"]
    S0 = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    kind = int(con.bus.cart.kind)
    cfg = EnvConfig.from_settings(R.settings_for(game))
    return ref, S0, rom, kind, cfg


def _batch(S, n):
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape).copy(), S)


INSTR_GAMES = ("pong", "breakout", "freeway", "space_invaders", "seaquest",
               "ms_pacman", "road_runner", "elevator_action", "montezuma_revenge",
               "robotank")


@pytest.mark.parametrize("game", INSTR_GAMES)
def test_micro_cpu_per_instruction(game):
    from jaxtari.fast import MAPPER_FIELDS, TIA_FIELDS, TRACE_FIELDS, run  # noqa: PLC0415
    from tests.test_fast_stage1 import _first_divergence  # noqa: PLC0415
    _, S0, rom, kind, _ = _setup(game)
    fields = TRACE_FIELDS + MAPPER_FIELDS + TIA_FIELDS + ("data_bus", "pw_act", "pw_reg",
                                                          "pw_val", "hmove_blank_next")
    n = 20_000
    tr = {}
    for cpu in ("switch", "micro"):
        step = make_step(rom, kind, cpu=cpu)
        _, t = jax.jit(lambda s, step=step: run(step, s, n, fields))(S0)
        tr[cpu] = {k: np.asarray(v) for k, v in t.items()}
    first = _first_divergence(tr["micro"], tr["switch"], n, fields)
    assert first is None, (f"{game}: micro vs switch first divergence at instruction "
                           f"{first[0]} field {first[1]}: micro {first[3]} switch {first[4]}")


@pytest.mark.parametrize("game", BATCH_GAMES)
def test_batched_per_frame(game):
    ref, S0, rom, kind, cfg = _setup(game)
    roll = make_batched_rollout(rom, kind, cfg, mode="fb", record_fb=True)
    acts = jnp.asarray(ref["actions"][:N_STEPS], jnp.int32)[None]
    out = jax.jit(roll)(_batch(S0, 1), acts)
    st = ref["steps"]
    ram, fb, fbp = (np.asarray(out[k][0]) for k in ("ram", "fb", "fb_prev"))
    for i in range(N_STEPS):
        for name, a, b in (("ram", ram[i], st["ram"][i]), ("framebuffer", fb[i], st["fb"][i]),
                           ("framebuffer_prev", fbp[i], st["fb_prev"][i])):
            if not np.array_equal(a, b):
                d = np.argwhere(a != b)
                pytest.fail(f"{game}: env step {i + 1} {name} differs at {len(d)} positions, "
                            f"first {d[:4].tolist()}")
    fin = out["state"]
    assert int(fin.frame[0]) == int(st["frame"][N_STEPS - 1])
    assert int(fin.PC[0]) == int(st["PC"][N_STEPS - 1])
    assert not bool(fin.pw_overflow[0])


def _scan_single(env_step, S, actions):
    def body(s, a):
        s = env_step(s, a)
        return s, (s.ram, s.framebuffer, s.framebuffer_prev)
    return jax.lax.scan(body, S, actions)


@pytest.mark.parametrize("game", ("seaquest", "pong"))
def test_batched_equals_single(game):
    ref, S0, rom, kind, cfg = _setup(game)
    B, H = 8, 6
    rng = np.random.default_rng(7)
    acts = rng.integers(0, 18, size=(B, H)).astype(np.int32)
    SB = _batch(S0, B)
    ram = np.asarray(SB.ram).copy()
    for b in range(1, B):                       # lane 0 unperturbed
        cells = rng.choice(128, size=b % 4 + 1, replace=False)
        ram[b, cells] = rng.integers(0, 256, size=len(cells))
    SB = SB._replace(ram=jnp.asarray(ram))
    env_step = jax.jit(lambda s, a: _scan_single(make_env_step(make_frame(make_step(rom, kind)),
                                                               cfg), s, a))
    singles = []
    for b in range(B):
        Sb = jax.tree_util.tree_map(lambda x: x[b], SB)
        _, (r, f, fp) = env_step(Sb, jnp.asarray(acts[b]))
        singles.append((np.asarray(r), np.asarray(f), np.asarray(fp)))
    out_fb = jax.jit(make_batched_rollout(rom, kind, cfg, mode="fb", chunk=3,
                                          record_fb=True))(SB, jnp.asarray(acts))
    out_h = jax.jit(make_batched_rollout(rom, kind, cfg, mode="hash", chunk=3, unroll=3,
                                         conds=False))(
        SB, jnp.asarray(acts))
    hfun = jax.jit(lambda fb: screen_hash(jax.vmap(row_hash)(fb), cfg.y_start,
                                          cfg.screen_height))
    for b in range(B):
        r, f, fp = singles[b]
        np.testing.assert_array_equal(np.asarray(out_fb["ram"][b]), r, err_msg=f"lane {b} ram")
        np.testing.assert_array_equal(np.asarray(out_h["ram"][b]), r,
                                      err_msg=f"lane {b} ram (hash mode)")
        np.testing.assert_array_equal(np.asarray(out_fb["fb"][b]), f, err_msg=f"lane {b} fb")
        np.testing.assert_array_equal(np.asarray(out_fb["fb_prev"][b]), fp,
                                      err_msg=f"lane {b} fb_prev")
        want = np.stack([np.asarray(hfun(jnp.asarray(f[h]))) for h in range(H)])
        np.testing.assert_array_equal(np.asarray(out_fb["screen_hash"][b]), want,
                                      err_msg=f"lane {b} hash")
        np.testing.assert_array_equal(np.asarray(out_h["screen_hash"][b]), want,
                                      err_msg=f"lane {b} hash (hash mode)")
        np.testing.assert_array_equal(np.asarray(out_h["instructions"][b]),
                                      np.asarray(out_fb["instructions"][b]))
    # lanes really diverged
    assert len({np.asarray(out_fb["ram"][b, -1]).tobytes() for b in range(B)}) > B // 2


# ------------------------------------------------------------- flip API -- #

def _ref_flip_run(rom, kind, cfg, S, fkind, fval, at, H):
    """flip_runs.jl semantics on the stage-3 single-lane step (Python driver)."""
    from jaxtari.fast.frame import BUDGET  # noqa: PLC0415
    from jaxtari.fast.inputs import apply_action, paddle_action  # noqa: PLC0415
    step = make_step(rom, kind)

    @jax.jit
    def run_until(S, start, count, nmax):
        def cond(c):
            s, cnt, k = c
            return (s.frame == start) & (cnt < BUDGET) & (k < nmax)

        def body(c):
            s, cnt, k = c
            return step(s), cnt + 1, k + 1
        return jax.lax.while_loop(cond, body, (S, count, jnp.int32(0)))

    jstep = jax.jit(step)
    rams, screens, n = [], [], 0
    for _ in range(H):
        if cfg.uses_paddles:
            S = paddle_action(S, 0, cfg.swap_paddles)
        S = apply_action(S, 0, player=cfg.agent_player, paddle_mode=cfg.uses_paddles,
                         swap_paddles=cfg.swap_paddles)
        swap = S.buffer_swap_pending
        S = S._replace(framebuffer=jnp.where(swap, S.framebuffer_prev, S.framebuffer),
                       framebuffer_prev=jnp.where(swap, S.framebuffer, S.framebuffer_prev),
                       buffer_swap_pending=jnp.zeros_like(swap))
        start, count = S.frame, jnp.int32(0)
        while True:
            lim = (at - n) if (fkind and n <= at) else 1 << 30
            S, count, k = run_until(S, start, count, jnp.int32(lim))
            n += int(k)
            if int(S.frame) != int(start) or int(count) >= BUDGET:
                break
            if fkind and n == at:          # the flipped instruction
                v = jnp.uint8(fval & 0xFF)
                if fkind == 1:
                    S2 = jstep(S._replace(P=v))._replace(P=S.P)
                elif fkind == 2:
                    S2 = jstep(S)._replace(PC=jnp.uint16(fval))
                elif fkind == 3:
                    S2 = jstep(S._replace(X=v))._replace(X=S.X)
                else:
                    S2 = jstep(S._replace(Y=v))._replace(Y=S.Y)
                S, count, n = S2, count + 1, n + 1
        rams.append(np.asarray(S.ram))
        y0 = cfg.y_start
        screens.append(np.asarray(S.framebuffer)[y0:y0 + cfg.screen_height])
    return np.stack(rams), screens


def _pick_flips(rom, kind, S0):
    """Real decision instances from the first 3,000 instructions of the base."""
    from jaxtari.fast import run  # noqa: PLC0415
    from jaxtari.cpu.tables import ADDRESSING_MODE_TABLE  # noqa: PLC0415
    modes = np.asarray(ADDRESSING_MODE_TABLE)
    _, tr = jax.jit(lambda s: run(make_step(rom, kind), s, 3000,
                                  ("PC", "P", "X", "Y")))(S0)
    pcs = np.asarray(tr["PC"])
    romv = np.asarray(rom)
    mask = len(romv) - 1
    ops = romv[(pcs.astype(np.int64)) & mask]   # opcode at the PC after instruction j
    flips = []
    # branch (P toggled in the tested flag), PC override, X / Y index moves
    br = [j for j in range(200, 2999) if ops[j] & 0x1F == 0x10]
    for j in br[:1] + br[len(br) // 2:len(br) // 2 + 1]:
        flag = (0x80, 0x40, 0x01, 0x02)[(ops[j] >> 6) & 3]
        flips.append((1, int(tr["P"][j]) ^ flag, j + 1))
    flips.append((2, int(pcs[1500]), 1200))
    ix = [j for j in range(300, 2999) if modes[ops[j]] in (3, 6, 9)]
    iy = [j for j in range(300, 2999) if modes[ops[j]] in (4, 7, 10)]
    if ix:
        flips.append((3, (int(tr["X"][ix[0]]) + 1) & 0xFF, ix[0] + 1))
    if iy:
        flips.append((4, (int(tr["Y"][iy[0]]) + 1) & 0xFF, iy[0] + 1))
    return flips


@pytest.mark.parametrize("game", ("seaquest", "pong"))
def test_flip_rollouts(game):
    from jaxtari.fast.flip import make_flip_rollouts  # noqa: PLC0415
    ref, S0, rom, kind, cfg = _setup(game)
    H = 3
    flips = _pick_flips(rom, kind, S0)
    # make the flips land in different frames: also one far into frame 2
    flips.append((2, int(S0.PC), 7000))
    k, v, a = (np.array(x, np.int32) for x in zip(*flips))
    flip = jax.jit(make_flip_rollouts(rom, kind, cfg, H, mode="hash", chunk=4))
    out = flip(S0, k, v, a)
    base_ram, base_scr = _ref_flip_run(rom, kind, cfg, S0, 0, 0, 0, H)
    np.testing.assert_array_equal(np.asarray(out["base_ram"][0]), base_ram)
    n_changed = 0
    for f, (fk, fv, fa) in enumerate(flips):
        ram, scr = _ref_flip_run(rom, kind, cfg, S0, fk, fv, fa, H)
        np.testing.assert_array_equal(np.asarray(out["ram"][f]), ram,
                                      err_msg=f"flip {f} {flips[f]} ram")
        vis = np.array([not np.array_equal(scr[h], base_scr[h]) for h in range(H)])
        np.testing.assert_array_equal(np.asarray(out["changed"][f]), vis,
                                      err_msg=f"flip {f} {flips[f]} changed")
        n_changed += int((ram != base_ram).any())
    assert n_changed >= 1, "no flip changed RAM: the test exercises nothing"
