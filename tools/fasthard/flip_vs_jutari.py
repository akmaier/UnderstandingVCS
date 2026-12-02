"""Cross-check the FASTHARD flip API against jutari's flip_runs.jl.

    # 1. FASTHARD: play f* frames, pick decisions, write the flip_runs.jl request
    #    and the FASTHARD flip results
    JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/flip_vs_jutari.py prepare seaquest 30 4 /tmp/fj
    # 2. jutari (separate process)
    julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl seaquest 30 4 \
        /tmp/fj/seaquest.req /tmp/fj/seaquest.bin
    # 3. compare
    python3 tools/fasthard/flip_vs_jutari.py compare seaquest 30 4 /tmp/fj

Decisions: real decision instances in the first H frames after f* — branches
(P with the tested flag toggled), indexed reads/stores (X or Y + 1), RTS/JMP-ind
style PC moves (PC := the base PC two instructions later), spread over the frames.
flip_runs.jl asserts that jutari's registers and RAM before every decision equal
the request (= FASTHARD's state); compare checks the RAM per frame of the base
and every flip run and the screen-changed flags.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np


def prepare(game, fstar, hmax, out):
    import os  # noqa: PLC0415
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import load_state  # noqa: PLC0415
    from jaxtari.cpu.tables import ADDRESSING_MODE_TABLE  # noqa: PLC0415
    from jaxtari.fast import make_step, run  # noqa: PLC0415
    from jaxtari.fast import reference as R  # noqa: PLC0415
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    from jaxtari.fast.flip import make_flip_rollouts  # noqa: PLC0415
    from jaxtari.fast.inputs import apply_action, paddle_action  # noqa: PLC0415

    S0, rom, kind, cfg = load_state(game)
    acts = np.asarray(R.load_actions()[:fstar], np.int32)[None]
    roll = jax.jit(make_batched_rollout(rom, kind, cfg, mode="fb"))
    Sf = jax.tree_util.tree_map(lambda x: x[0], roll(
        jax.tree_util.tree_map(lambda x: x[None], S0), acts)["state"])
    # state trace from the frame start (NOOP inputs; later NOOP frame starts are no-ops
    # for registers / RAM)
    S1 = Sf
    if cfg.uses_paddles:
        S1 = paddle_action(S1, 0, cfg.swap_paddles)
    S1 = apply_action(S1, 0, player=cfg.agent_player, paddle_mode=cfg.uses_paddles,
                      swap_paddles=cfg.swap_paddles)
    base = jax.jit(make_flip_rollouts(rom, kind, cfg, hmax, mode="fb"))(
        Sf, jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.int32))
    fe = np.cumsum(np.asarray(base["base_instructions"][0])).astype(np.int64)
    n = int(fe[-1])
    flds = ("A", "X", "Y", "SP", "PC", "P", "ram")
    _, tr = jax.jit(lambda s: run(make_step(rom, kind), s, n, flds))(S1)
    tr = {k: np.asarray(v) for k, v in tr.items()}

    def before(i):
        if i == 0:
            return [int(getattr(S1, k)) for k in flds[:-1]], np.asarray(S1.ram)
        return [int(tr[k][i - 1]) for k in flds[:-1]], tr["ram"][i - 1]

    modes = np.asarray(ADDRESSING_MODE_TABLE)
    romv = np.asarray(rom)
    pcs = np.concatenate([[int(S1.PC)], tr["PC"][:-1]]).astype(np.int64)   # PC before i
    ops = romv[pcs & (len(romv) - 1)]
    rng = np.random.default_rng(3)
    dec = []
    for i in sorted(rng.choice(np.arange(10, n - 10), size=4000, replace=False)):
        op = int(ops[i])
        regs, _ = before(i)
        if op & 0x1F == 0x10:
            flag = (0x80, 0x40, 0x01, 0x02)[(op >> 6) & 3]
            dec.append((i, 1, regs[5] ^ flag))
        elif op in (0x60, 0x6C, 0x40):
            dec.append((i, 2, int(pcs[i + 2])))
        elif modes[op] in (3, 6, 9):
            dec.append((i, 3, (regs[1] + 1) & 0xFF))
        elif modes[op] in (4, 7, 10):
            dec.append((i, 4, (regs[2] + 1) & 0xFF))
    by = {}
    for d in dec:
        by.setdefault(d[1], []).append(d)
    pick = []
    for k in sorted(by):
        lst = by[k]
        pick += [lst[j] for j in np.linspace(0, len(lst) - 1, min(6, len(lst))).astype(int)]
    pick.sort()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{game}.req", "wb") as fh:
        fh.write(struct.pack("<i", hmax))
        fh.write(np.asarray(fe, "<i4").tobytes())
        fh.write(struct.pack("<i", len(pick)))
        for i, kd, v in pick:
            regs, ram = before(i)
            fh.write(np.asarray([i, kd, v] + regs, "<i4").tobytes())
            fh.write(np.asarray(ram, np.uint8).tobytes())
    k, v, a = (np.asarray(x, np.int32) for x in zip(*[(d[1], d[2], d[0]) for d in pick]))
    res = jax.jit(make_flip_rollouts(rom, kind, cfg, hmax, mode="hash"))(Sf, k, v, a)
    np.savez(out / f"{game}_fast.npz", base=np.asarray(res["base_ram"][0]),
             ram=np.asarray(res["ram"]), changed=np.asarray(res["changed"]),
             dec=np.asarray(pick))
    print(f"{game}: {len(pick)} decisions (kinds {sorted(by)}), frame ends {fe.tolist()}")


def compare(game, fstar, hmax, out):
    out = Path(out)
    z = np.load(out / f"{game}_fast.npz")
    raw = (out / f"{game}.bin").read_bytes()
    h, n = struct.unpack("<ii", raw[:8])
    assert h == hmax and n == len(z["dec"])
    p = 8
    base = np.frombuffer(raw[p:p + h * 128], np.uint8).reshape(h, 128)
    p += h * 128
    ok = np.array_equal(base, z["base"])
    print(f"base RAM equal: {ok}")
    bad = 0
    for j in range(n):
        ram = np.frombuffer(raw[p:p + h * 128], np.uint8).reshape(h, 128)
        p += h * 128
        vis = np.frombuffer(raw[p:p + h], np.uint8).astype(bool)
        p += h
        r_ok = np.array_equal(ram, z["ram"][j])
        v_ok = np.array_equal(vis, z["changed"][j])
        bad += (not r_ok) or (not v_ok)
        print(f"  decision {tuple(int(x) for x in z['dec'][j])}: RAM {'ok' if r_ok else 'DIFF'}"
              f" vis {'ok' if v_ok else 'DIFF'} (jutari vis {vis.astype(int).tolist()}, "
              f"RAM changed frames {[(ram[f] != base[f]).any() for f in range(h)].count(True)})")
    print(f"{game}: {n - bad}/{n} flip runs identical (RAM per frame + vis); base {ok}")
    return ok and bad == 0


if __name__ == "__main__":
    cmd, game, fstar, hmax, out = sys.argv[1:6]
    if cmd == "prepare":
        prepare(game, int(fstar), int(hmax), out)
    else:
        sys.exit(0 if compare(game, int(fstar), int(hmax), out) else 1)
