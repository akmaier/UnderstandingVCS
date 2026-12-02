"""FASTHARD — a jit/vmap/scan-able full-system hard machine (see jaxtari/FASTHARD.md).

Stage 1: CPU + RAM + 2K/4K ROM + RIOT + TIA timing (no rendering), validated
per instruction against the eager reference (`jaxtari.console.console_step`).
"""
from jaxtari.fast.state import FastState, from_console, to_ram, to_regs  # noqa: F401
from jaxtari.fast.step import make_step, run, TRACE_FIELDS  # noqa: F401
