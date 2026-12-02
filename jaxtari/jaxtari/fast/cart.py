"""FASTHARD cartridge mappers (stage 2) — traceable port of `jaxtari/cart/system.py`.

The mapper kind is static (Python, per ROM); the mutable mapper state lives in
three `FastState` arrays that every kind carries (fixed shapes, so a batch of
states always has one pytree structure):

* `bank`    int32      F8/F6/F4 (+SC) current 4K bank (eager `Cart.current_bank`;
                       0 for 2K/4K/E0/FE, never changed there),
* `slices`  int32[3]   E0 slot 0..2 slice indices (eager `Cart.slice_slots`;
                       zeros for every other kind),
* `sc_ram`  uint8[128] Superchip on-cart RAM (eager `Cart.ram`; zeros for
                       non-SC kinds).

`make_mapper(rom, kind)` returns `(read, write)`:

    value, upd = read(S, raw, a)     # raw: the address the CPU put on the bus
                                     #      (un-masked; FE needs its A13),
                                     # a  : raw & 0x1FFF
    upd = write(S, a, v)             # a  : raw & 0x1FFF (the eager bus passes
                                     #      the masked address to cart_poke)

`upd` is a dict of new mapper fields. The bus applies it only when the access
decodes to the cartridge (A12 = 1). Semantics are exactly the eager
`cart_peek` / `cart_poke`:

* hotspots fire on ANY cart access, read or write (incl. the CPU's dummy reads
  and the RMW double write); a read returns the byte of the bank current at
  the time of the access, the switch happens after it;
* SC kinds: reads of $1080-$10FF return `sc_ram[a & 0x7F]` (no hotspot check),
  writes to $1000-$107F store into `sc_ram[a & 0x7F]`; reads of the write
  window return ROM, writes of the read window are dropped;
* E0: slots 0..2 ($1000/$1400/$1800) map `slices[slot]`, slot 3 ($1C00) is
  fixed slice 7; $1FE0-$1FE7 / $1FE8-$1FEF / $1FF0-$1FF7 set slot 0 / 1 / 2
  to `a & 7` on read and write;
* FE: no state; byte = `rom[(raw & 0xFFF) + (0x1000 if A13(raw) == 0 else 0)]`
  ($Fxxx -> lower 4K, $Dxxx -> upper 4K); writes do nothing.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxtari.cart.system import (
    E0_FIXED_SLICE, KIND_2K, KIND_4K, KIND_E0, KIND_F4, KIND_F4SC, KIND_F6,
    KIND_F6SC, KIND_F8, KIND_F8SC, KIND_FE, _DEFAULT_BANK,
)

ROM_SIZE = {KIND_2K: 2048, KIND_4K: 4096, KIND_F8: 8192, KIND_F8SC: 8192,
            KIND_F6: 16384, KIND_F6SC: 16384, KIND_F4: 32768, KIND_F4SC: 32768,
            KIND_E0: 8192, KIND_FE: 8192}

SC_KINDS = (KIND_F8SC, KIND_F6SC, KIND_F4SC)

# (first hotspot, last hotspot) in the 13-bit cart window; bank = a - first.
_HOTSPOTS = {KIND_F8: (0x1FF8, 0x1FF9), KIND_F8SC: (0x1FF8, 0x1FF9),
             KIND_F6: (0x1FF6, 0x1FF9), KIND_F6SC: (0x1FF6, 0x1FF9),
             KIND_F4: (0x1FF4, 0x1FFB), KIND_F4SC: (0x1FF4, 0x1FFB)}


def mapper_defaults(kind: int) -> dict:
    """Power-on mapper fields (eager `Cart.__init__` / `cart_reset`, except that
    the SC RAM LCG init is the eager cart's business: `from_console` copies the
    live bytes). Used to fill states that predate stage 2."""
    return dict(bank=jnp.int32(_DEFAULT_BANK[int(kind)]),
                slices=jnp.zeros((3,), jnp.int32),
                sc_ram=jnp.zeros((128,), jnp.uint8))


def make_mapper(rom, kind: int):
    kind = int(kind)
    if kind not in ROM_SIZE:
        raise NotImplementedError(f"FASTHARD: cart kind {kind}")
    rom = np.asarray(rom, dtype=np.uint8)
    if rom.shape != (ROM_SIZE[kind],):
        raise ValueError(f"ROM size {rom.shape} does not match kind {kind}")
    rom_j = jnp.asarray(rom)

    def _rd(i):
        return rom_j[i].astype(jnp.int32)

    if kind in (KIND_2K, KIND_4K):
        mask = 0x07FF if kind == KIND_2K else 0x0FFF

        def read(S, raw, a):
            return _rd(a & mask), {}

        def write(S, a, v):
            return {}

    elif kind == KIND_FE:
        def read(S, raw, a):
            upper = (raw & 0x2000) == 0
            return _rd((raw & 0x0FFF) + jnp.where(upper, 0x1000, 0)), {}

        def write(S, a, v):
            return {}

    elif kind == KIND_E0:
        hot_lo, hot_hi = 0x1FE0, 0x1FF7
        slot_ids = jnp.arange(3, dtype=jnp.int32)

        def _switch(S, a):
            hot = (a >= hot_lo) & (a <= hot_hi)
            slot = (a - hot_lo) >> 3
            sel = hot & (slot_ids == slot)
            return {"slices": jnp.where(sel, a & 7, S.slices).astype(jnp.int32)}

        def read(S, raw, a):
            slot = (a - 0x1000) >> 10            # 0..3 for cart addresses
            sl = jnp.where(slot < 3, S.slices[jnp.clip(slot, 0, 2)], E0_FIXED_SLICE)
            return _rd(sl * 0x0400 + (a & 0x03FF)), _switch(S, a)

        def write(S, a, v):
            return _switch(S, a)

    else:   # F8 / F6 / F4, plain or SC
        lo, hi = _HOTSPOTS[kind]
        sc = kind in SC_KINDS

        def _switch(S, a):
            hot = (a >= lo) & (a <= hi)
            return {"bank": jnp.where(hot, a - lo, S.bank).astype(jnp.int32)}

        if sc:
            def read(S, raw, a):
                in_rd = (a & 0x1F80) == 0x1080
                rom_v = _rd(S.bank * 0x1000 + (a & 0x0FFF))
                v = jnp.where(in_rd, S.sc_ram[a & 0x7F].astype(jnp.int32), rom_v)
                upd = _switch(S, a)
                upd["bank"] = jnp.where(in_rd, S.bank, upd["bank"])
                return v, upd

            def write(S, a, v):
                in_wr = (a & 0x1F80) == 0x1000
                i = a & 0x7F
                sc_ram = S.sc_ram.at[i].set(
                    jnp.where(in_wr, (v & 0xFF).astype(jnp.uint8), S.sc_ram[i]))
                upd = _switch(S, a)
                upd["bank"] = jnp.where(in_wr, S.bank, upd["bank"])
                upd["sc_ram"] = sc_ram
                return upd
        else:
            def read(S, raw, a):
                return _rd(S.bank * 0x1000 + (a & 0x0FFF)), _switch(S, a)

            def write(S, a, v):
                return _switch(S, a)

    return read, write
