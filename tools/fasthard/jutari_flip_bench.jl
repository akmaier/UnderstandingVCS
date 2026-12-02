# jutari_flip_bench.jl — jutari (Julia) throughput on the FASTHARD flip workload.
#
# Boot (60 NOOP + 4 RESET, conformance RomSettings), play 10 random-action frames,
# then L independent lanes (deepcopies; lane l gets RAM byte (l mod 128) += l so the
# lanes diverge like flip runs) each run F NOOP frames exactly as flip_runs.jl does
# (pre-frame action + buffer swap, step until the TIA frame changes or 25,000
# instructions). Reports frames/s and instructions/s, single thread (lanes in
# sequence) and with Threads.@threads over lanes.
#
#   julia -t 12 --project=jutari tools/fasthard/jutari_flip_bench.jl seaquest 48 10

include(joinpath(@__DIR__, "..", "jutari_trace_dump.jl"))   # _settings_for_rom

using JuTari.CPU: step
const E = JuTari.Env
const BUDGET = 25_000

function noop_frame!(env)
    env.terminal = false
    s = env.settings
    paddles = E.romsettings_uses_paddles(s)
    paddles && E._apply_paddle_action!(env, 0)
    E.apply_action!(env.console, 0; paddle_mode = paddles,
                    swap_paddles = E.romsettings_swap_paddles(s),
                    player = E.romsettings_agent_player(s))
    tia = env.console.bus.tia
    if tia.buffer_swap_pending
        tia.framebuffer, tia.framebuffer_prev = tia.framebuffer_prev, tia.framebuffer
        tia.buffer_swap_pending = false
    end
    start = tia.frame
    count = 0
    while count < BUDGET && env.console.bus.tia.frame == start
        step(env.console.cpu, env.console.bus)
        count += 1
    end
    E.romsettings_get_reward(env.settings, env.console)
    env.terminal = E.romsettings_is_terminal(env.settings, env.console)
    return count
end

function lanes(env, L)
    out = [deepcopy(env) for _ in 1:L]
    for l in 1:L
        r = out[l].console.bus.ram
        i = (l - 1) % length(r) + 1
        r[i] = UInt8((Int(r[i]) + l) & 0xFF)
    end
    return out
end

function bench_main(argv)
    game, L, F = argv[1], parse(Int, argv[2]), parse(Int, argv[3])
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "$game.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    for a in (3, 4, 1, 0, 11, 12, 2, 5, 0, 1)
        env_step!(env, a)
    end
    noop_frame!(deepcopy(env))                       # compile
    for (label, threaded) in (("single", false), ("threads=$(Threads.nthreads())", true))
        ls = lanes(env, L)
        counts = zeros(Int, L)
        t = time()
        if threaded
            Threads.@threads for l in 1:L
                for _ in 1:F
                    counts[l] += noop_frame!(ls[l])
                end
            end
        else
            for l in 1:L, _ in 1:F
                counts[l] += noop_frame!(ls[l])
            end
        end
        dt = time() - t
        n = sum(counts)
        println("{\"engine\": \"jutari\", \"game\": \"$game\", \"mode\": \"$label\", ",
                "\"lanes\": $L, \"frames_per_lane\": $F, \"wall_s\": $(round(dt, digits=3)), ",
                "\"frames_per_s\": $(round(L * F / dt, digits=1)), ",
                "\"instr_per_s\": $(round(n / dt, digits=0)), \"instr_total\": $n}")
    end
end

bench_main(ARGS)
