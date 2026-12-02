# intervene.jl — exact interventions for the Paper-1 gradient-calibration study.
#
# For one game and scene f*: boot exactly as the conformance harness (60 NOOP + 4
# RESET, the per-ROM RomSettings of tools/jutari_trace_dump.jl), play the fixed
# action stream to f*, then hold NOOP for H_max frames. For every RAM cell u and
# every value v in {x-16, x-1, x+1, x+16} (mod 256, x = RAM[u] at f*), set
# RAM[u] := v on a copy of the environment and rerun the same NOOP frames on the
# hard machine. Records the RAM after each horizon frame for the unperturbed run
# and for every intervention, and per intervention and frame whether the screen
# differs from the unperturbed run (the effect is visible on screen).
#
# The NOOP frames bypass env_step!'s terminal short-circuit (env.terminal is
# cleared before each frame), so an intervention that ends the game still
# emulates every frame — the same frames record_scene.py records in jaxtari.
#
#   julia --project=jutari tools/p1_gradient_calibration/intervene.jl \
#       pong 120,240,360 64 results/p1_gradcal/interventions

include(joinpath(@__DIR__, "..", "jutari_trace_dump.jl"))   # _settings_for_rom (no main run)

using JuTari.Env: StellaEnvironment, env_reset!, env_step!, get_ram, get_screen

const ACTIONS_FILE = joinpath(@__DIR__, "..", "breakout_video", "output",
                              "breakout_random_actions.txt")
const DELTAS = (-16, -1, 1, 16)

function noop_frame!(env)
    env.terminal = false
    env_step!(env, 0)
end

"""RAM after each of `hmax` NOOP frames from `env` (mutated). Returns UInt8[hmax, 128]
and the screens (Vector of frames), or, given `ref` screens, a UInt8[hmax] flag that is 1
where the screen differs from `ref` (the intervention is visible on screen)."""
function run_noop(env, hmax; ref = nothing)
    out = Array{UInt8}(undef, hmax, 128)
    scr = Vector{Any}(undef, hmax)
    vis = zeros(UInt8, hmax)
    for h in 1:hmax
        noop_frame!(env)
        out[h, :] = UInt8.(get_ram(env))
        s = copy(get_screen(env))
        ref === nothing ? (scr[h] = s) : (vis[h] = UInt8(s != ref[h]))
    end
    ref === nothing ? (out, scr) : (out, vis)
end

function run_interventions(argv)
    game, scenes_s, hmax_s, outdir = argv[1], argv[2], argv[3], argv[4]
    hmax = parse(Int, hmax_s)
    mkpath(outdir)
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "$game.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    actions = Int[parse(Int, strip(l)) for l in eachline(ACTIONS_FILE) if !isempty(strip(l))]
    done = 0
    for fstar in sort(parse.(Int, split(scenes_s, ",")))
        t0 = time()
        for i in done+1:fstar
            env_step!(env, actions[i])
        end
        done = fstar
        ram0 = UInt8.(get_ram(env))
        base, base_scr = run_noop(deepcopy(env), hmax)
        # ram[h, o, u, d]: RAM cell o after horizon frame h, intervention on u with DELTAS[d]
        ram = Array{UInt8}(undef, hmax, 128, 128, length(DELTAS))
        vis = Array{UInt8}(undef, hmax, 128, length(DELTAS))   # screen differs at frame h
        for u in 1:128, (d, dv) in enumerate(DELTAS)
            e = deepcopy(env)
            e.console.bus.ram[u] = UInt8(mod(Int(ram0[u]) + dv, 256))
            ram[:, :, u, d], vis[:, u, d] = run_noop(e, hmax; ref = base_scr)
        end
        path = joinpath(outdir, "$(game)_f$(fstar).bin")
        open(path, "w") do io
            write(io, Int32(hmax), Int32(length(DELTAS)), Int32.(collect(DELTAS)))
            write(io, ram0, permutedims(base, (2, 1)), permutedims(ram, (2, 1, 3, 4)))
            write(io, vis)   # vis[h, u, d] column-major = C order (d, u, h); absent in older files
        end
        println("$game f*=$fstar: $(128 * length(DELTAS)) interventions x $hmax frames ",
                "in $(round(time() - t0, digits = 1)) s -> $(basename(path))")
        flush(stdout)
    end
end

run_interventions(ARGS)
