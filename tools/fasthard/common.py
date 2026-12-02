"""Shared helpers for the FASTHARD stage-4 benchmarks (tools/fasthard/).

Booted states: `load_state(game)` returns the FastState after the conformance
boot (60 NOOP + 4 RESET, conformance RomSettings) plus `(rom, kind, cfg)`.
Source, in order: `tools/fasthard/states/<game>.npz` (portable, e.g. copied to
the cluster), else the eager boot cache of `jaxtari.fast.reference` (then the
npz is written for next time).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STATES = Path(__file__).resolve().parent / "states"
sys.path.insert(0, str(REPO / "jaxtari"))


def _cfg_dict(cfg):
    from dataclasses import asdict  # noqa: PLC0415
    return asdict(cfg)


def load_state(game: str):
    import jax.numpy as jnp  # noqa: PLC0415
    from jaxtari.fast import EnvConfig, FastState, from_console  # noqa: PLC0415
    f = STATES / f"{game}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        S = FastState(**{k: jnp.asarray(z["S_" + k]) for k in FastState._fields})
        cfg = EnvConfig(**{k: (tuple(v) if isinstance(v, (list, np.ndarray)) and k not in ()
                               else v) for k, v in z["cfg"].item().items()})
        return S, np.asarray(z["rom"], np.uint8), int(z["kind"]), cfg
    from jaxtari.fast import reference as R  # noqa: PLC0415
    ref = R.load(game, create=True)
    con = ref["console"]
    S = from_console(con, ref["left_paddle"])
    rom = np.asarray(con.bus.cart.rom, np.uint8)
    kind = int(con.bus.cart.kind)
    cfg = EnvConfig.from_settings(R.settings_for(game))
    STATES.mkdir(exist_ok=True)
    np.savez(f, rom=rom, kind=kind, cfg=np.array(_cfg_dict(cfg), dtype=object),
             **{"S_" + k: np.asarray(getattr(S, k)) for k in FastState._fields})
    return S, rom, kind, cfg


def hw() -> str:
    import platform  # noqa: PLC0415
    import jax  # noqa: PLC0415
    d = jax.devices()[0]
    return f"{platform.node()} {platform.machine()} jax {jax.__version__} {d.platform}:{d.device_kind}"


def setup_cache(path: str | None):
    if path:
        import jax  # noqa: PLC0415
        jax.config.update("jax_compilation_cache_dir", path)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)


os.environ.setdefault("XLA_FLAGS", os.environ.get("XLA_FLAGS", ""))
