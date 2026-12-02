"""FASTHARD stage 1 — the array-only machine state.

`FastState` is one NamedTuple of fixed-shape integer / bool `jnp` arrays (no
Python scalars that depend on data), so `jax.jit`, `jax.vmap` and `lax.scan`
work on it by construction. It mirrors the parts of the eager reference
(`jaxtari.console.Console`) that stage 1 models: CPU registers, the 128 B RIOT
RAM, the bus latches of `bus/system.py`, the RIOT timer/ports, and the *timing*
fields of the TIA (no register file, no framebuffer, no object positions).

Widths: registers / RAM / ports are uint8, PC uint16. The eager `cycles` is a
`jnp.uint64` that silently becomes uint32 without `jax_enable_x64` (the repo
default); FASTHARD stores it as uint32 too. `total_cycles` and the RIOT cycle
stamps are uint32 (the RIOT model is defined mod 2**32 anyway — xitari's
`uInt32`/`Int32` casts); beam/frame counters are int32.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

VSYNC_FINISH_NEVER = 0x7FFFFFFF


class FastState(NamedTuple):
    # --- CPU (jaxtari.types.CPUState) ---
    A: jnp.ndarray          # uint8
    X: jnp.ndarray          # uint8
    Y: jnp.ndarray          # uint8
    SP: jnp.ndarray         # uint8
    PC: jnp.ndarray         # uint16
    P: jnp.ndarray          # uint8
    cycles: jnp.ndarray     # uint32 (eager: uint64 -> uint32 without x64)
    # --- Bus (bus/system.py Bus) ---
    ram: jnp.ndarray        # uint8[128]
    data_bus: jnp.ndarray   # uint8  (Bus.data_bus_state)
    pending: jnp.ndarray    # int32  (Bus.pending_tia_cycles; 0 between instructions)
    # --- TIA timing (tia/system.py TIAState) ---
    scanline_cycle: jnp.ndarray     # int32
    color_clock: jnp.ndarray        # int32
    scanline: jnp.ndarray           # int32
    frame: jnp.ndarray              # int32
    lines_since_frame: jnp.ndarray  # int32
    total_cycles: jnp.ndarray       # uint32
    wsync_pending: jnp.ndarray      # bool
    vsync_active: jnp.ndarray       # bool
    vsync_finish_clock: jnp.ndarray  # int32
    vsync_reset_pending: jnp.ndarray  # bool
    vblank_active: jnp.ndarray      # bool
    buffer_swap_pending: jnp.ndarray  # bool
    color_loss_enabled: jnp.ndarray  # bool
    color_loss_active: jnp.ndarray  # bool
    max_scanlines: jnp.ndarray      # int32
    scanlines_per_frame: jnp.ndarray  # int32
    # TIA read side (collision latches are STUBBED in stage 1: held, only CXCLR clears)
    collisions: jnp.ndarray         # uint8[8]
    inpt: jnp.ndarray               # uint8[6]
    dump_enabled: jnp.ndarray       # bool
    dump_disabled_cycle: jnp.ndarray  # uint32
    paddle_dump: jnp.ndarray        # bool[4]   (TIAState.paddle_use_dump_pot)
    paddle_needed: jnp.ndarray      # int32[4]  int(1.6*r*0.01e-6*1.19e6), precomputed
    # --- RIOT (riot/system.py RIOTState) ---
    my_timer: jnp.ndarray           # uint32
    interval_shift: jnp.ndarray     # uint32
    cycles_when_set: jnp.ndarray    # uint32
    read_after_int: jnp.ndarray     # bool
    cycles_when_int_reset: jnp.ndarray  # uint32
    swcha_in: jnp.ndarray           # uint8
    swchb_in: jnp.ndarray           # uint8
    swacnt: jnp.ndarray             # uint8
    swbcnt: jnp.ndarray             # uint8
    swcha_out: jnp.ndarray          # uint8
    swchb_out: jnp.ndarray          # uint8
    # --- Cartridge mapper state (stage 2; cart/system.py Cart, see fast/cart.py) ---
    bank: jnp.ndarray               # int32     Cart.current_bank (F8/F6/F4[SC])
    slices: jnp.ndarray             # int32[3]  Cart.slice_slots (E0; zeros otherwise)
    sc_ram: jnp.ndarray             # uint8[128] Cart.ram (SC kinds; zeros otherwise)
    # --- TIA render state (stage 3; tia/system.py TIAState, see fast/tia.py) ---
    regs: jnp.ndarray               # uint8[64]  TIAState.registers
    pw_act: jnp.ndarray             # int32[PW_CAP] pending_writes activation clocks
    pw_reg: jnp.ndarray             # int32[PW_CAP] register (0x40/0x41 = RESP0/1 pseudo)
    pw_val: jnp.ndarray             # int32[PW_CAP] value (new x for the pseudo regs)
    pw_n: jnp.ndarray               # int32  number of queued writes (insertion order)
    pw_overflow: jnp.ndarray        # bool   a write was dropped (queue full) -> invalid
    p0_x: jnp.ndarray               # int32 object positions 0..159
    p1_x: jnp.ndarray
    m0_x: jnp.ndarray
    m1_x: jnp.ndarray
    bl_x: jnp.ndarray
    grp0_old: jnp.ndarray           # int32 VDEL shadows
    grp1_old: jnp.ndarray
    enabl_old: jnp.ndarray
    hmove_blank: jnp.ndarray        # bool  hmove_blank_pending
    hmove_blank_next: jnp.ndarray   # bool  hmove_blank_pending_next
    hmove_motion_next: jnp.ndarray  # int32[5]
    p0_skip: jnp.ndarray            # bool  p0_skip_first
    p1_skip: jnp.ndarray            # bool  p1_skip_first
    last_hmove_clock: jnp.ndarray   # int32
    cosmic_ark: jnp.ndarray         # bool  m0_cosmic_ark
    cosmic_counter: jnp.ndarray     # int32 m0_cosmic_counter
    cosmic_line: jnp.ndarray        # int32 m0_cosmic_line
    pf_reflect: jnp.ndarray         # bool
    vblank_d1_carry: jnp.ndarray    # bool
    allow_hmove_blanks: jnp.ndarray  # bool (per ROM)
    y_start_row: jnp.ndarray        # int32 (per ROM)
    screen_height_rows: jnp.ndarray  # int32 (per ROM)
    framebuffer: jnp.ndarray        # uint8[312, 160]
    framebuffer_prev: jnp.ndarray   # uint8[312, 160]
    cx_miss: jnp.ndarray            # bool  internal: a CXxx read needs the catch-up table
    paddle_pos: jnp.ndarray         # int32 env: left paddle = PADDLE_VALUES[paddle_pos]


def _u8(x):
    return jnp.uint8(int(x) & 0xFF)


def _u32(x):
    return jnp.uint32(int(x) & 0xFFFFFFFF)


def _i32(x):
    return jnp.int32(int(x))


def _b(x):
    return jnp.bool_(bool(x))


def paddle_needed_cycles(resistance: int) -> int:
    """The eager `tia_peek` dump-pot threshold, computed exactly as there."""
    return int(1.6 * int(resistance) * 0.01e-6 * 1.19e6)


def from_console(console, left_paddle: int | None = None) -> FastState:
    """Convert an eager `jaxtari.console.Console` (between instructions) to a
    `FastState`, including the live cart mapper state (`current_bank`, the
    E0 `slice_slots`, the SC `ram` bytes). The eager `Cart` is mutable and
    shared by every `Console` of a run, so convert BEFORE stepping on.
    `cart_reset` semantics need no special case: the eager `console_reset`
    already applied it to the cart this copies."""
    cpu, bus = console.cpu, console.bus
    cart = bus.cart
    slices = list(cart.slice_slots) if cart.slice_slots else [0, 0, 0]
    sc_ram = np.zeros(128, np.uint8)
    if len(cart.ram):
        sc_ram[:] = np.frombuffer(bytes(cart.ram), dtype=np.uint8)
    tia, riot = bus.tia, bus.riot
    # `pending_tia_cycles` is normally 0 between instructions, but
    # `console_reset` leaves the two reset-vector reads counted (2): the eager
    # first instruction after a reset then sees its TIA writes 2 cycles late.
    # Carry it over as-is so that quirk is reproduced.
    pres = np.asarray(tia.paddle_resistance)
    from jaxtari.fast.tia import PW_CAP  # noqa: PLC0415
    from jaxtari.fast.inputs import paddle_index  # noqa: PLC0415
    pw = list(tia.pending_writes)
    if len(pw) > PW_CAP:
        raise ValueError(f"{len(pw)} pending TIA writes > PW_CAP={PW_CAP}")
    pw_arr = np.zeros((3, PW_CAP), np.int32)
    for j, (act, reg, val) in enumerate(pw):
        pw_arr[:, j] = (int(act), int(reg), int(val))
    fbp = tia.framebuffer_prev if tia.framebuffer_prev is not None else tia.framebuffer
    return FastState(
        A=_u8(cpu.A), X=_u8(cpu.X), Y=_u8(cpu.Y), SP=_u8(cpu.SP),
        PC=jnp.uint16(int(cpu.PC) & 0xFFFF), P=_u8(cpu.P),
        cycles=_u32(cpu.cycles),
        ram=jnp.asarray(np.asarray(bus.ram, dtype=np.uint8)),
        data_bus=_u8(bus.data_bus_state),
        pending=jnp.int32(int(bus.pending_tia_cycles)),
        scanline_cycle=_i32(tia.scanline_cycle),
        color_clock=_i32(tia.color_clock),
        scanline=_i32(tia.scanline),
        frame=_i32(tia.frame),
        lines_since_frame=_i32(tia.lines_since_frame),
        total_cycles=_u32(tia.total_cycles),
        wsync_pending=_b(tia.wsync_pending),
        vsync_active=_b(tia.vsync_active),
        vsync_finish_clock=_i32(tia.vsync_finish_clock),
        vsync_reset_pending=_b(tia.vsync_reset_pending),
        vblank_active=_b(tia.vblank_active),
        buffer_swap_pending=_b(tia.buffer_swap_pending),
        color_loss_enabled=_b(tia.color_loss_enabled),
        color_loss_active=_b(tia.color_loss_active),
        max_scanlines=_i32(tia.max_scanlines),
        scanlines_per_frame=_i32(tia.scanlines_per_frame),
        collisions=jnp.asarray(np.asarray(tia.collisions, dtype=np.uint8)),
        inpt=jnp.asarray(np.asarray(tia.inpt, dtype=np.uint8)),
        dump_enabled=_b(tia.dump_enabled),
        dump_disabled_cycle=_u32(tia.dump_disabled_cycle),
        paddle_dump=jnp.asarray(np.asarray(tia.paddle_use_dump_pot, dtype=bool)),
        paddle_needed=jnp.asarray(
            np.array([paddle_needed_cycles(r) for r in pres], dtype=np.int32)),
        my_timer=_u32(riot.my_timer),
        interval_shift=_u32(riot.interval_shift),
        cycles_when_set=_u32(riot.cycles_when_set),
        read_after_int=_b(riot.read_after_int),
        cycles_when_int_reset=_u32(riot.cycles_when_int_reset),
        swcha_in=_u8(riot.swcha_in), swchb_in=_u8(riot.swchb_in),
        swacnt=_u8(riot.swacnt), swbcnt=_u8(riot.swbcnt),
        swcha_out=_u8(riot.swcha_out), swchb_out=_u8(riot.swchb_out),
        bank=_i32(cart.current_bank),
        slices=jnp.asarray(np.array(slices, dtype=np.int32)),
        sc_ram=jnp.asarray(sc_ram),
        regs=jnp.asarray(np.asarray(tia.registers, dtype=np.uint8)),
        pw_act=jnp.asarray(pw_arr[0]), pw_reg=jnp.asarray(pw_arr[1]),
        pw_val=jnp.asarray(pw_arr[2]), pw_n=_i32(len(pw)), pw_overflow=_b(False),
        p0_x=_i32(tia.p0_x), p1_x=_i32(tia.p1_x), m0_x=_i32(tia.m0_x),
        m1_x=_i32(tia.m1_x), bl_x=_i32(tia.bl_x),
        grp0_old=_i32(tia.grp0_old), grp1_old=_i32(tia.grp1_old),
        enabl_old=_i32(tia.enabl_old),
        hmove_blank=_b(tia.hmove_blank_pending),
        hmove_blank_next=_b(tia.hmove_blank_pending_next),
        hmove_motion_next=jnp.asarray(np.array([int(v) for v in tia.hmove_motion_next],
                                               np.int32)),
        p0_skip=_b(tia.p0_skip_first), p1_skip=_b(tia.p1_skip_first),
        last_hmove_clock=_i32(tia.last_hmove_clock),
        cosmic_ark=_b(tia.m0_cosmic_ark), cosmic_counter=_i32(tia.m0_cosmic_counter),
        cosmic_line=_i32(tia.m0_cosmic_line),
        pf_reflect=_b(tia.pf_reflect), vblank_d1_carry=_b(tia.vblank_d1_carry),
        allow_hmove_blanks=_b(tia.allow_hmove_blanks),
        y_start_row=_i32(tia.y_start_row),
        screen_height_rows=_i32(tia.screen_height_rows),
        framebuffer=jnp.asarray(np.asarray(tia.framebuffer, dtype=np.uint8)),
        framebuffer_prev=jnp.asarray(np.asarray(fbp, dtype=np.uint8)),
        cx_miss=_b(False),
        paddle_pos=_i32(paddle_index(left_paddle)),
    )


REG_FIELDS = ("A", "X", "Y", "SP", "PC", "P", "cycles")
TIMING_FIELDS = ("scanline_cycle", "color_clock", "scanline", "frame")
MAPPER_FIELDS = ("bank", "slices", "sc_ram")
# stage 3: TIA render state compared per instruction (not the framebuffers)
TIA_FIELDS = ("collisions", "regs", "pw_n", "p0_x", "p1_x", "m0_x", "m1_x", "bl_x",
              "grp0_old", "grp1_old", "enabl_old", "hmove_blank", "p0_skip", "p1_skip",
              "cosmic_line", "pf_reflect", "vblank_d1_carry", "inpt")


def to_ram(state: FastState) -> jnp.ndarray:
    """The 128 RIOT RAM bytes (uint8[..., 128])."""
    return state.ram


def to_regs(state: FastState) -> dict:
    """CPU registers as a dict of arrays (A, X, Y, SP, PC, P, cycles)."""
    return {k: getattr(state, k) for k in REG_FIELDS}
