# flip_core.jl — one flipped instruction of the boundary-term method (BOUNDARY.md).
#
# `flip_step!(console, kind, value)` executes the console's next instruction with one
# decision flipped, using the decision codes of jaxtari.diff.soft_boundary:
#
#   1 branch flip        run the branch with P := value, then restore P
#   2 control-flow move  run the instruction, then set PC := value
#   3 moved address (X)  run the instruction with X := value, then restore X
#   4 moved address (Y)  run the instruction with Y := value, then restore Y
#
# Shared by flip_runs.jl and the jutari unit tests (jutari/test/runtests.jl).

using JuTari.CPU: step

const K_BRANCH, K_PC, K_X, K_Y = 1, 2, 3, 4

function flip_step!(console, kind::Integer, value::Integer)
    cpu, bus = console.cpu, console.bus
    if kind == K_BRANCH
        p = cpu.P
        cpu.P = UInt8(value)
        step(cpu, bus)
        cpu.P = p
    elseif kind == K_PC
        step(cpu, bus)
        cpu.PC = UInt16(value)
    elseif kind == K_X
        x = cpu.X
        cpu.X = UInt8(value)
        step(cpu, bus)
        cpu.X = x
    elseif kind == K_Y
        y = cpu.Y
        cpu.Y = UInt8(value)
        step(cpu, bus)
        cpu.Y = y
    else
        error("flip_step!: unknown decision kind $kind")
    end
    return console
end
