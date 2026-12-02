"""FASTHARD — a jit/vmap/scan-able full-system hard machine (see jaxtari/FASTHARD.md).

Stage 1: CPU + RAM + 2K/4K ROM + RIOT + TIA timing (no rendering), validated
per instruction against the eager reference (`jaxtari.console.console_step`).
Stage 2: all cartridge mappers of `cart/system.py` (F8/F6/F4, SC, E0, FE).
"""
from jaxtari.fast.state import (  # noqa: F401
    MAPPER_FIELDS, FastState, from_console, to_ram, to_regs)
from jaxtari.fast.cart import make_mapper, mapper_defaults  # noqa: F401
from jaxtari.fast.step import make_step, run, TRACE_FIELDS  # noqa: F401
