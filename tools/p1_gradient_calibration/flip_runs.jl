# flip_runs.jl — jutari flip rollouts for the boundary-term method (BOUNDARY.md).
#
# For one scene (game, f*): boot exactly as intervene.jl, play the action stream to f*,
# then hold NOOP for H_max frames, stepping instruction by instruction exactly as
# env_step!(env, NOOP) does (pre-frame action, buffer swap, run until the TIA frame
# counter advances or the 25,000-instruction budget is spent). At every requested
# decision (instruction index i counted from f*, as in record_scene.py):
#   - assert jutari's registers and RAM equal the jaxtari recording before i;
#   - on a copy, execute instruction i with the decision flipped (flip_core.jl), finish
#     the frame and run NOOP frames to H_max, recording the RAM after each frame and
#     whether the screen differs from the unflipped run.
# The unflipped frame ends must equal the recording's frame_end (asserted).
#
# Request file (Int32 little endian): hmax, frame_end[hmax], n, then per decision
#   i, kind, value, A, X, Y, SP, PC, P (9 x Int32) and the 128 RAM bytes before i.
# Output file: Int32 hmax, n; UInt8 base[hmax, 128] (C order h, o); then per decision
#   UInt8 ram[hmax, 128] (C order) and UInt8 vis[hmax].
#
#   julia --project=jutari tools/p1_gradient_calibration/flip_runs.jl \
#       pong 120 16 results/.../pong_f120_flips.req results/.../pong_f120_flips.bin

include(joinpath(@__DIR__, "..", "jutari_trace_dump.jl"))   # _settings_for_rom (no main run)
include(joinpath(@__DIR__, "flip_core.jl"))

using JuTari.Env: StellaEnvironment, env_reset!, env_step!, get_ram, get_screen
const E = JuTari.Env

const ACTIONS_FILE = joinpath(@__DIR__, "..", "breakout_video", "output",
                              "breakout_random_actions.txt")
const BUDGET = 25_000

"""The pre-frame part of env_step!(env, NOOP) plus run_until_frame!'s buffer swap.
Returns the TIA frame counter at the start of the frame."""
function frame_start!(env)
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
    return tia.frame
end

"""The post-frame part of env_step! (reward / terminal bookkeeping)."""
function frame_finish!(env)
    E.romsettings_get_reward(env.settings, env.console)
    env.terminal = E.romsettings_is_terminal(env.settings, env.console)
    return env
end

"""Step until the frame that started at TIA frame `start` ends; `count` instructions
of it have run already. Returns the instruction count of the frame."""
function finish_frame!(env, start, count)
    while count < BUDGET && env.console.bus.tia.frame == start
        step(env.console.cpu, env.console.bus)
        count += 1
    end
    frame_finish!(env)
    return count
end

function read_request(path)
    io = open(path)
    hmax = read(io, Int32)
    fe = [Int(read(io, Int32)) for _ in 1:hmax]
    n = read(io, Int32)
    dec = Vector{NamedTuple}(undef, n)
    for k in 1:n
        v = [Int(read(io, Int32)) for _ in 1:9]
        ram = read(io, 128)
        dec[k] = (i = v[1], kind = v[2], value = v[3], regs = v[4:9], ram = ram)
    end
    close(io)
    return Int(hmax), fe, dec
end

function check_state(env, d)
    c = env.console.cpu
    got = (Int(c.A), Int(c.X), Int(c.Y), Int(c.SP), Int(c.PC), Int(c.P))
    want = Tuple(d.regs)
    ram = UInt8.(get_ram(env))
    if got != want || ram != d.ram
        bad = findall(ram .!= d.ram) .- 1
        error("state mismatch before instruction $(d.i): regs jutari $got jaxtari $want; " *
              "RAM cells differ: $bad")
    end
end

function flip_main(argv)
    game, fstar, hmax_s, req, outpath = argv[1], parse(Int, argv[2]), argv[3], argv[4], argv[5]
    hmax, fe, dec = read_request(req)
    @assert hmax == parse(Int, hmax_s)
    order = sortperm([d.i for d in dec])
    rom_path = joinpath(@__DIR__, "..", "rom_sweep", "roms", "$game.bin")
    env = StellaEnvironment(read(rom_path), _settings_for_rom(rom_path))
    env_reset!(env; boot_noop_steps = 60, boot_reset_steps = 4)
    actions = Int[parse(Int, strip(l)) for l in eachline(ACTIONS_FILE) if !isempty(strip(l))]
    for k in 1:fstar
        env_step!(env, actions[k])
    end
    t0 = time()
    base = Array{UInt8}(undef, hmax, 128)
    base_scr = Vector{Any}(undef, hmax)
    flips = [Array{UInt8}(undef, hmax, 128) for _ in dec]
    vis = [zeros(UInt8, hmax) for _ in dec]
    pending = Dict{Int, Vector{Int}}()                   # flip copy -> frame it is in
    copies = Dict{Int, Any}()
    next = 1
    gi = 0                                               # global instruction index
    for h in 1:hmax
        start = frame_start!(env)
        count = 0
        while count < BUDGET && env.console.bus.tia.frame == start
            while next <= length(order) && dec[order[next]].i == gi
                k = order[next]
                d = dec[k]
                check_state(env, d)
                e = deepcopy(env)
                flip_step!(e.console, d.kind, d.value)
                finish_frame!(e, start, count + 1)
                flips[k][1:h-1, :] .= base[1:h-1, :]
                flips[k][h, :] = UInt8.(get_ram(e))
                copies[k] = e
                next += 1
            end
            step(env.console.cpu, env.console.bus)
            count += 1
            gi += 1
        end
        frame_finish!(env)
        gi == fe[h] || error("frame $h ends at instruction $gi, recording has $(fe[h])")
        base[h, :] = UInt8.(get_ram(env))
        base_scr[h] = copy(get_screen(env))
        # Copies flipped during this frame finished it already; compare its screen now.
        for (k, e) in copies
            haskey(pending, k) && continue
            vis[k][h] = UInt8(get_screen(e) != base_scr[h])
            pending[k] = [h]
        end
        # Copies flipped in earlier frames run this frame as a whole NOOP frame.
        for (k, e) in copies
            pending[k][1] == h && continue
            e.terminal = false
            env_step!(e, 0)
            flips[k][h, :] = UInt8.(get_ram(e))
            vis[k][h] = UInt8(get_screen(e) != base_scr[h])
        end
    end
    next > length(order) || error("$(length(order) - next + 1) decisions beyond the last frame")
    open(outpath, "w") do io
        write(io, Int32(hmax), Int32(length(dec)))
        write(io, permutedims(base, (2, 1)))
        for k in eachindex(dec)
            write(io, permutedims(flips[k], (2, 1)), vis[k])
        end
    end
    println("$game f*=$fstar: $(length(dec)) flip runs x <= $hmax frames in ",
            "$(round(time() - t0, digits = 1)) s -> $(basename(outpath))")
end

abspath(PROGRAM_FILE) == (@__FILE__) && flip_main(ARGS)
