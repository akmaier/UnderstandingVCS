# joystick_runs.jl — exact joystick interventions for the boundary-term study (todo 3.3).
#
# For one scene (game, f*): boot as intervene.jl, play the action stream to f*, then run
# H_max frames with NOOP and, on copies, with each direction held (UP, DOWN, LEFT,
# RIGHT = ALE actions 2, 5, 4, 3, the order of joystick_pass.py's causes). Records the
# RAM after every frame and whether the screen differs from the NOOP run.
#
# Output (little endian): Int32 hmax; UInt8 base[hmax, 128] (C order h, o); then per
# direction UInt8 ram[hmax, 128] and UInt8 vis[hmax].
#
#   julia --project=jutari tools/p1_gradient_calibration/joystick_runs.jl \
#       space_invaders 120 64 results/p1_gradcal/boundary/space_invaders_f120_joy.bin

include(joinpath(@__DIR__, "..", "jutari_trace_dump.jl"))   # _settings_for_rom (no main run)

using JuTari.Env: StellaEnvironment, env_reset!, env_step!, get_ram, get_screen

const ACTIONS_FILE = joinpath(@__DIR__, "..", "breakout_video", "output",
                              "breakout_random_actions.txt")
const DIR_ACTIONS = (2, 5, 4, 3)      # UP, DOWN, LEFT, RIGHT

function hold(env, action, hmax)
    ram = Array{UInt8}(undef, hmax, 128)
    scr = Vector{Any}(undef, hmax)
    for h in 1:hmax
        env.terminal = false
        env_step!(env, action)
        ram[h, :] = UInt8.(get_ram(env))
        scr[h] = copy(get_screen(env))
    end
    ram, scr
end

function joystick_main(argv)
    game, fstar, hmax, outpath = argv[1], parse(Int, argv[2]), parse(Int, argv[3]), argv[4]
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "$game.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    actions = Int[parse(Int, strip(l)) for l in eachline(ACTIONS_FILE) if !isempty(strip(l))]
    for k in 1:fstar
        env_step!(env, actions[k])
    end
    base, bscr = hold(deepcopy(env), 0, hmax)
    open(outpath, "w") do io
        write(io, Int32(hmax), permutedims(base, (2, 1)))
        for a in DIR_ACTIONS
            ram, scr = hold(deepcopy(env), a, hmax)
            write(io, permutedims(ram, (2, 1)), UInt8[scr[h] != bscr[h] for h in 1:hmax])
        end
    end
    println("$game f*=$fstar: NOOP + 4 held directions x $hmax frames -> $(basename(outpath))")
end

joystick_main(ARGS)
