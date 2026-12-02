"""FASTHARD stage 3 — the frame loop and the env step.

    frame = make_frame(step)                     # S -> S   (one xitari update())
    env_step = make_env_step(step, cfg)          # (S, action) -> S
    cfg = EnvConfig.from_settings(settings)      # static per-ROM choices

`frame` is `console.run_until_frame`: if the previous frame completed
(`buffer_swap_pending`), swap `framebuffer` / `framebuffer_prev` first; then
step until the TIA frame counter changes or 25,000 instructions ran (xitari's
`execute(25000)` budget -> a grey/partial frame that keeps the beam state).
A `lax.while_loop`; under `vmap` finished lanes are frozen by the batching rule.

`env_step` is `StellaEnvironment.step` for the conformance harness: illegal
action -> NOOP, the paddle update (paddle games), `apply_action` (joystick
nibble + trigger, or the paddle fire bit), one frame. Reward / terminal are not
modelled (the RomSettings read RAM; a terminal env makes eager steps no-ops).

`boot(S_reset, cfg, ...)` is a Python driver over jitted frames reproducing
`StellaEnvironment.reset(boot_noop_steps, boot_reset_steps, construction_probe)`
from the state `console_reset` leaves (`reset_state` = fresh TIA/RIOT/CPU from
a template, RAM optionally kept, the cart's SC RAM kept and its bank reset).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from jaxtari.console import _UPDATE_INSTRUCTION_BUDGET
from jaxtari.fast.inputs import apply_action, console_switches, paddle_action

BUDGET = _UPDATE_INSTRUCTION_BUDGET


def make_frame(step, budget: int = BUDGET):
    def frame(S):
        swap = S.buffer_swap_pending
        S = S._replace(
            framebuffer=jnp.where(swap, S.framebuffer_prev, S.framebuffer),
            framebuffer_prev=jnp.where(swap, S.framebuffer, S.framebuffer_prev),
            buffer_swap_pending=jnp.zeros_like(swap))
        start = S.frame

        def cond(c):
            s, k = c
            return (k < budget) & (s.frame == start)

        def body(c):
            s, k = c
            return step(s), k + 1

        S, _ = jax.lax.while_loop(cond, body, (S, jnp.int32(0)))
        return S
    return frame


@dataclass(frozen=True)
class EnvConfig:
    uses_paddles: bool = False
    swap_paddles: bool = False
    agent_player: int = 0
    legal: tuple = tuple(range(18))     # action -> action or NOOP
    pal: bool = False
    screen_height: int = 210
    y_start: int = 34
    hmove_blanks: bool = True
    difficulty: tuple = (False, False)
    starting_actions: tuple = ()
    console_switch_starts: tuple = ()

    @staticmethod
    def from_settings(st) -> "EnvConfig":
        def get(name, default):
            try:
                v = getattr(st, name)()
            except AttributeError:
                return default
            return default if v is None else v
        up = bool(st.uses_paddles())
        try:
            legal = tuple(a if st.is_legal_action(a) else 0 for a in range(18))
        except AttributeError:
            legal = tuple(range(18))
        diff = get("difficulty", (False, False))
        return EnvConfig(
            uses_paddles=up,
            swap_paddles=bool(st.swap_paddles()) if up else False,
            agent_player=int(getattr(st, "agent_player", lambda: 0)()),
            legal=legal,
            pal=bool(get("pal", False)),
            screen_height=int(get("screen_height", 210)),
            y_start=int(get("screen_y_start", 34)),
            hmove_blanks=bool(get("hmove_blanks", True)),
            difficulty=(bool(diff[0]), bool(diff[1])),
            starting_actions=tuple(int(a) for a in get("starting_actions", [])),
            console_switch_starts=tuple(int(a) for a in get("console_switch_starts", [])),
        )


def make_env_step(frame, cfg: EnvConfig):
    legal = jnp.asarray(cfg.legal, jnp.int32)

    def env_step(S, action):
        a = legal[jnp.asarray(action, jnp.int32)]
        if cfg.uses_paddles:
            S = paddle_action(S, a, cfg.swap_paddles)
        S = apply_action(S, a, player=cfg.agent_player, paddle_mode=cfg.uses_paddles,
                         swap_paddles=cfg.swap_paddles)
        return frame(S)
    return env_step


# ---------------------------------------------------------------- boot -- #

def reset_state(template, S, keep_ram: bool):
    """`console_reset(console, keep_ram)` on a FastState: `template` is
    `from_console(console_reset(initial_console(rom)))` of a FRESH cart (power-on
    bank / slices, reset vector read); the cart's SC RAM survives a reset."""
    T = template
    return T._replace(ram=S.ram if keep_ram else T.ram, sc_ram=S.sc_ram,
                      paddle_pos=S.paddle_pos)


def _boot_burn(S, cfg: EnvConfig, frame_j, n_noop: int, n_reset: int):
    import numpy as np  # noqa: PLC0415
    S = S._replace(
        max_scanlines=jnp.int32(342 if cfg.pal else 290),
        screen_height_rows=jnp.int32(cfg.screen_height),
        scanlines_per_frame=jnp.int32(312 if cfg.pal else 262),
        color_loss_enabled=jnp.bool_(cfg.pal),
        color_loss_active=jnp.bool_(False),
        y_start_row=jnp.int32(cfg.y_start),
        allow_hmove_blanks=jnp.bool_(cfg.hmove_blanks),
        paddle_pos=jnp.int32(_default_pos()))
    if cfg.uses_paddles:
        S = paddle_action(S, 0, cfg.swap_paddles)
    else:
        S = S._replace(inpt=S.inpt.at[0:4].set(np.uint8(0)))
    d0, d1 = cfg.difficulty
    sw = dict(p0_difficulty_a=d0, p1_difficulty_a=d1)
    S = console_switches(S, **sw)
    for _ in range(n_noop):
        S = frame_j(apply_action(S, 0))
    if n_reset > 0:
        S = console_switches(S, reset_pressed=True, **sw)
        for _ in range(n_reset):
            S = frame_j(apply_action(S, 0))
        S = console_switches(S, **sw)
    for a in cfg.starting_actions:
        if cfg.uses_paddles:
            S = paddle_action(S, a, cfg.swap_paddles)
        S = frame_j(apply_action(S, a, paddle_mode=cfg.uses_paddles,
                                 swap_paddles=cfg.swap_paddles))
    for s in cfg.console_switch_starts:
        S = console_switches(S, select_pressed=(s == 46), reset_pressed=(s == 40), **sw)
        S = frame_j(S)
    if cfg.console_switch_starts:
        S = console_switches(S, **sw)
    return S


def _default_pos():
    from jaxtari.fast.inputs import paddle_index  # noqa: PLC0415
    return paddle_index(None)


def boot(template, cfg: EnvConfig, frame_j, n_noop: int = 60, n_reset: int = 4,
         construction_probe: bool = False):
    """`StellaEnvironment.reset(...)` (without random NOOPs) on FastStates.
    `template` = the FastState of a fresh `console_reset` (see `reset_state`);
    `frame_j` = a jitted `make_frame(step)`."""
    S = reset_state(template, template, keep_ram=False)
    if construction_probe and n_noop > 0:
        S = S._replace(max_scanlines=jnp.int32(262), scanlines_per_frame=jnp.int32(262))
        for _ in range(60):
            S = frame_j(apply_action(S, 0))
        S = reset_state(template, S, keep_ram=True)
        S = _boot_burn(S, cfg, frame_j, n_noop, n_reset)
        S = reset_state(template, S, keep_ram=True)
    return _boot_burn(S, cfg, frame_j, n_noop, n_reset)
