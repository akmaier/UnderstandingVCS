# miss_trace.jl — where an exact intervention leaves the recorded path (todo.md 5.3).
#
# For one scene (game, f*): boot and play to f* as flip_runs.jl, then run H_max NOOP
# frames instruction by instruction, once unperturbed and once per requested cause
# (RAM[u] += d at f*). Per run it records, per instruction (index counted from f* as in
# record_scene.py), the PC before the instruction and a signature of the TIA / RIOT I/O
# values it read (bus trace). For each cause it reports
#   i1  = the first instruction whose PC differs from the unperturbed run (-1: none),
#   io1 = the first instruction whose I/O read values differ (-1: none),
# both within H_max frames.
#
# Request: text lines "u d" (u = 0..127 RAM cell, d = signed step).
# Output:  text lines "u d i1 io1".
#
#   julia --project=jutari tools/p1_gradient_calibration/miss_trace.jl \
#       pong 120 64 req.txt out.txt

include(joinpath(@__DIR__, "flip_runs.jl"))   # boot, frame_start!, BUDGET (flip_main not run: guarded below)

using JuTari.Bus: trace_enable!, trace_take!, trace_disable!

_is_io(a) = (a & 0x1000) == 0 && ((a & 0x80) == 0 || (a & 0x200) != 0)

"""Run hmax NOOP frames from a copy of env; returns (pc[], iosig[])."""
function trace_run(env, hmax)
    pcs, sig = Int[], UInt64[]
    trace_enable!()
    for h in 1:hmax
        start = frame_start!(env)
        count = 0
        trace_take!()
        while count < BUDGET && env.console.bus.tia.frame == start
            push!(pcs, Int(env.console.cpu.PC))
            step(env.console.cpu, env.console.bus)
            s = UInt64(0)
            for (kind, _, _, _, a, v) in trace_take!()
                if kind === :peek && _is_io(Int(a))
                    s = hash((Int(a) & 0x1FFF, v), s)
                end
            end
            push!(sig, s)
            count += 1
        end
        frame_finish!(env)
    end
    trace_disable!()
    return pcs, sig
end

function first_diff(a, b)
    n = min(length(a), length(b))
    for i in 1:n
        a[i] != b[i] && return i - 1
    end
    return length(a) == length(b) ? -1 : n
end

function miss_main(argv)
    game, fstar, hmax, req, outpath = argv[1], parse(Int, argv[2]), parse(Int, argv[3]), argv[4], argv[5]
    causes = [Tuple(parse.(Int, split(l))) for l in eachline(req) if !isempty(strip(l))]
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "$game.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    actions = Int[parse(Int, strip(l)) for l in eachline(ACTIONS_FILE) if !isempty(strip(l))]
    for k in 1:fstar
        env_step!(env, actions[k])
    end
    bpc, bsig = trace_run(deepcopy(env), hmax)
    open(outpath, "w") do io
        for (u, d) in causes
            e = deepcopy(env)
            ram = e.console.bus.ram
            ram[u + 1] = UInt8(mod(Int(ram[u + 1]) + d, 256))
            pc, sig = trace_run(e, hmax)
            i1 = first_diff(pc, bpc)
            n = i1 < 0 ? min(length(sig), length(bsig)) : i1 + 1    # signatures up to the divergence
            io1 = first_diff(sig[1:n], bsig[1:n])
            println(io, "$u $d $i1 $io1")
        end
    end
    println("$game f*=$fstar: $(length(causes)) causes traced over $hmax frames -> $(basename(outpath))")
end

miss_main(ARGS)
