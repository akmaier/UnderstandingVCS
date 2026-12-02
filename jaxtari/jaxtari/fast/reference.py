"""FASTHARD validation helpers: eager-reference boots and per-step recordings.

The eager machine (`jaxtari.console` / `env.StellaEnvironment`) is the
reference for FASTHARD. Booting it (60 NOOP + 4 RESET frames, the conformance
harness settings of `tools/jaxtari_dump.py`) takes ~7 min per game on a laptop,
and one eager env step several seconds, so the tests share ONE cache per game:

    <repo>/jaxtari/.pytest_cache/d/fasthard_eager/<game>_<romhash>_<eagerhash>.pkl

holding the pickled post-boot eager `Console` (+ the env's paddle positions) and
the eager per-env-step RAM / full framebuffer for the fixed action stream
`tools/breakout_video/output/breakout_random_actions.txt`.

Pre-populate the cache serially (one process; the laptop must not run several):

    cd jaxtari && JAX_PLATFORMS=cpu .venv/bin/python -m jaxtari.fast.reference \
        pong seaquest robotank ...
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROMS = REPO / "tools" / "rom_sweep" / "roms"
JAXTARI = REPO / "jaxtari" / "jaxtari"
ACTIONS = REPO / "tools" / "breakout_video" / "output" / "breakout_random_actions.txt"
CACHE = REPO / "jaxtari" / ".pytest_cache" / "d" / "fasthard_eager"
N_STEPS = 60


def eager_hash() -> str:
    """Hash of the eager engine sources + the harness settings map (cache key)."""
    h = hashlib.sha256()
    for sub in ("cpu", "bus", "cart", "riot", "tia", "env", "games", "io"):
        for p in sorted((JAXTARI / sub).glob("*.py")):
            h.update(p.read_bytes())
    h.update((JAXTARI / "console.py").read_bytes())
    h.update((REPO / "tools" / "jaxtari_dump.py").read_bytes())
    return h.hexdigest()[:16]


def load_actions(path: Path = ACTIONS) -> list[int]:
    return [int(s) for s in (ln.strip() for ln in path.read_text().splitlines())
            if s and not s.startswith("#")]


def settings_for(game: str):
    """The conformance-harness RomSettings (`tools/jaxtari_dump.py`)."""
    sys.path.insert(0, str(REPO / "tools"))
    import jaxtari_dump  # noqa: PLC0415
    return jaxtari_dump._settings_for_rom(ROMS / f"{game}.bin")


def rom_bytes(game: str) -> np.ndarray:
    return np.frombuffer((ROMS / f"{game}.bin").read_bytes(), dtype=np.uint8)


def cache_path(game: str) -> Path:
    key = hashlib.sha256((ROMS / f"{game}.bin").read_bytes()).hexdigest()[:12]
    return CACHE / f"{game}_{key}_{eager_hash()}.pkl"


def _record(game: str, n_steps: int) -> dict:
    import jax.numpy as jnp  # noqa: PLC0415
    from jaxtari.env.stella_environment import StellaEnvironment  # noqa: PLC0415

    env = StellaEnvironment(rom_bytes(game), settings_for(game))
    t0 = time.time()
    env.reset(boot_noop_steps=60, boot_reset_steps=4)
    t_boot = time.time() - t0
    out = {
        "console": pickle.dumps(env._console),
        "left_paddle": env._left_paddle, "right_paddle": env._right_paddle,
        "boot_seconds": t_boot,
    }
    acts = load_actions()[:n_steps]
    rec = {k: [] for k in ("ram", "fb", "fb_prev", "frame", "swap", "terminal",
                           "PC", "cycles")}
    t0 = time.time()
    for a in acts:
        env.step(int(a))
        c = env._console
        tia = c.bus.tia
        rec["ram"].append(np.asarray(c.bus.ram, np.uint8))
        rec["fb"].append(np.asarray(tia.framebuffer, np.uint8))
        rec["fb_prev"].append(np.asarray(tia.framebuffer_prev, np.uint8))
        rec["frame"].append(int(tia.frame))
        rec["swap"].append(bool(tia.buffer_swap_pending))
        rec["terminal"].append(bool(env._terminal))
        rec["PC"].append(int(c.cpu.PC))
        rec["cycles"].append(int(c.cpu.cycles) & 0xFFFFFFFF)
    out["steps"] = {k: np.asarray(v) for k, v in rec.items()}
    out["actions"] = np.asarray(acts, np.int32)
    out["step_seconds"] = (time.time() - t0) / max(1, len(acts))
    del jnp
    return out


def load(game: str, n_steps: int = N_STEPS, create: bool = True) -> dict | None:
    """The cached eager reference for `game` (boot + `n_steps` env steps).
    `out["console"]` is a FRESH unpickled post-boot eager Console each call."""
    f = cache_path(game)
    if f.exists():
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        if len(d["steps"]["ram"]) >= n_steps:
            d["console"] = pickle.loads(d["console"])
            return d
    if not create:
        return None
    d = _record(game, n_steps)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(d, fh)
    os.replace(tmp, f)
    d["console"] = pickle.loads(d["console"])
    return d


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    for g in sys.argv[1:]:
        t = time.time()
        d = load(g)
        print(f"{g}: boot {d['boot_seconds']:.0f}s, step {d['step_seconds']:.1f}s, "
              f"total {time.time() - t:.0f}s", flush=True)
