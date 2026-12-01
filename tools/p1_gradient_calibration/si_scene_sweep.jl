# si_scene_sweep.jl — Paper-1 gradient-calibration study, mechanism 1: joystick -> cannon.
#
# The Fig. 5 sampler drives the Space Invaders cannon position directly from the
# joystick; its gradient d(cannon x)/d(joystick) has the same sign pattern in every
# state: RIGHT +, LEFT -, UP 0, DOWN 0 (its magnitude depends only on the sampler).
# This script measures, over many scenes, how often the hard machine agrees.
#
# Scenes: frame f = F0, F0+STEP, ... of the fixed action stream after the standard
# boot (60 NOOP + 4 RESET; SpaceInvadersRomSettings as in the conformance tools);
# on game over the game is reset with the same boot (as ALE does), so every
# scene is live play.
# Per scene and direction a in {UP, DOWN, LEFT, RIGHT}: hold a for K frames vs.
# NOOP for K frames on copies of the hard machine; record the cannon x change
# (RAM[$1C], 1-based index 29) per frame and the number of changed pixels. Also
# records, for RIGHT and LEFT, the first frame (<= MAXK) at which holding the
# direction changes the cannon x relative to NOOP (-1: not within MAXK), which
# separates temporarily inactive control (respawn, wave change) from walls.
#
#   julia --project=jutari tools/p1_gradient_calibration/si_scene_sweep.jl [out.tsv]

include(joinpath(@__DIR__, "..", "jutari_trace_dump.jl"))   # _settings_for_rom

using JuTari.Env: StellaEnvironment, env_reset!, env_step!, get_ram, get_screen

const NOOP, UP, RIGHT, LEFT, DOWN = 0, 2, 3, 4, 5
const K = 8
const MAXK = 200
const F0, FSTEP, F1 = 100, 50, 3600
const XIDX = 29
const ACTIONS_FILE = joinpath(@__DIR__, "..", "breakout_video", "output",
                              "breakout_random_actions.txt")

function hold(env, a)
    e = deepcopy(env)
    for _ in 1:K
        e.terminal = false
        env_step!(e, a)
    end
    e
end

function first_move(env, a)
    b, e = deepcopy(env), deepcopy(env)
    for k in 1:MAXK
        b.terminal = false; env_step!(b, NOOP)
        e.terminal = false; env_step!(e, a)
        get_ram(e)[XIDX] != get_ram(b)[XIDX] && return k
    end
    -1
end

function sweep(out)
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "space_invaders.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    actions = Int[parse(Int, strip(l)) for l in eachline(ACTIONS_FILE) if !isempty(strip(l))]
    open(out, "w") do io
        println(io, "frame\tx\tterminal\tdx_up\tdx_down\tdx_left\tdx_right\tpx_up\tpx_down\tpx_left\tpx_right\tfirst_right\tfirst_left")
        done = 0
        for f in F0:FSTEP:F1
            for i in done+1:f
                env_step!(env, actions[i])
                # game over: restart as ALE does, so every scene is live play
                env.terminal && env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
            end
            done = f
            base = hold(env, NOOP)
            xb, sb = Int(get_ram(base)[XIDX]), get_screen(base)
            dx, px = Float64[], Int[]
            for a in (UP, DOWN, LEFT, RIGHT)
                e = hold(env, a)
                push!(dx, (Int(get_ram(e)[XIDX]) - xb) / K)
                push!(px, count(get_screen(e) .!= sb))
            end
            println(io, join(Any[f, Int(get_ram(env)[XIDX]), env.terminal, dx..., px...,
                               first_move(env, RIGHT), first_move(env, LEFT)], "\t"))
        end
    end
    println("wrote $out")
end

sweep(length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "..", "results", "p1_gradcal", "si_scenes.tsv"))
