"""Relaxation knobs of the executed SOFT-STE step (`soft_step.set_relaxation`).

The branch-gate sharpness alpha and the optional address-relaxation
temperature T change only the surrogate gradient: forward values stay exact
(Theorem 1). Defaults (alpha = 10, T = 0) are the paper's SOFT-STE step.
"""
from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import pytest

from jaxtari.diff import initial_soft_bus, initial_soft_cpu_state, soft_step

ss = importlib.import_module("jaxtari.diff.soft_step")

TABLE = [10.0, 20.0, 30.0, 50.0, 90.0]          # ROM $F010.. ; X = 2 reads 30


@pytest.fixture(autouse=True)
def _restore_defaults():
    yield
    ss.set_relaxation()


def _rom(prog, table_at=0x10, size=4096):
    rom = jnp.zeros((size,), jnp.float32)
    for i, b in enumerate(prog):
        rom = rom.at[i].set(float(b))
    for i, v in enumerate(TABLE):
        rom = rom.at[table_at + i].set(v)
    return rom


def _lda_abs_x(x):
    """A after LDA $F010,X as a function of a float X."""
    bus = initial_soft_bus(_rom([0xBD, 0x10, 0xF0]))
    state = initial_soft_cpu_state()._replace(X=x)
    s, _ = soft_step(state, bus)
    return s.A


def test_defaults_are_the_paper_step():
    assert ss.BRANCH_ALPHA == 10.0 and ss.ADDR_RELAX_T == 0.0


def test_address_relaxation_forward_exact_and_gives_index_gradient():
    x = jnp.float32(2.0)
    a0, g0 = jax.value_and_grad(_lda_abs_x)(x)
    assert float(a0) == 30.0 and float(g0) == 0.0          # T = 0: no index gradient
    ss.set_relaxation(addr_T=0.5)
    a1, g1 = jax.value_and_grad(_lda_abs_x)(x)
    assert float(a1) == 30.0                                 # forward unchanged
    assert float(g1) > 0.0                                   # table rises around X = 2
    ss.set_relaxation(addr_T=0.5)
    a2, g2 = jax.value_and_grad(_lda_abs_x)(jnp.float32(1.0))
    assert float(a2) == 20.0 and float(g2) > 0.0


def test_address_relaxation_leaves_content_gradient_one_hot():
    ss.set_relaxation(addr_T=0.5)

    def a_of_rom(rom):
        bus = initial_soft_bus(rom)
        state = initial_soft_cpu_state()._replace(X=jnp.float32(2.0))
        return soft_step(state, bus)[0].A

    g = jax.grad(a_of_rom)(_rom([0xBD, 0x10, 0xF0]))
    nz = jnp.nonzero(g)[0].tolist()
    assert nz == [0x12] and float(g[0x12]) == 1.0


def _bne_pc(pz):
    """PC after BNE +4 as a function of the soft Z flag (Z clear -> taken)."""
    bus = initial_soft_bus(_rom([0xD0, 0x04]))
    state = initial_soft_cpu_state()._replace(P_Z=pz)
    return soft_step(state, bus)[0].PC


def test_branch_alpha_changes_gradient_not_forward():
    pc10, g10 = jax.value_and_grad(_bne_pc)(jnp.float32(0.0))
    ss.set_relaxation(alpha=3.0)
    pc3, g3 = jax.value_and_grad(_bne_pc)(jnp.float32(0.0))
    assert float(pc10) == float(pc3)
    assert float(g10) != float(g3)
