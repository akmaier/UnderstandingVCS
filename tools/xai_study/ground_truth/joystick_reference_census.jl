# joystick_reference_census.jl — the repaired joystick cause on the reference alone (todo.md 7.3).
#
# For each game it builds the Paper-2 shared state the way the battery runners do (seed-0
# stream, f90 checkpoint, 15-frame window, the oracle's cause list) and reports:
#   * the true effect of joystick:RIGHT_hold on the position output (n_changed_px at f105,
#     the shared testbed's read_y) and on the value output (the content byte that the
#     Phase-B rule pick_content_idx selects: the candidate byte with the largest oracle |Δ|
#     over all causes). The content byte is picked twice, with and without the joystick
#     cause, because the joystick now takes part in that choice;
#   * the cause-density gate (>= 4 causes with |Δy| > 0.5 at the position output), with and
#     without the joystick cause;
#   * diagnostics for games where the joystick has no effect: each of the 18 actions held
#     for the 15-frame window (first frame whose RAM leaves the recorded run; changed RAM
#     cells, labelled cells and pixels at f105), four actions held for 60 frames (to f150,
#     against the seed-0 stream extended to f150), the recorded run's own activity from f90
#     to f105, and the CPU's reads of the input ports (SWCHA, SWCHB, INPT0-5) per frame from
#     f1 to f150, taken with JuTari's bus trace.
# Writes OUTDIR/<game>.json and OUTDIR/<game>_screens.bin: the screens at f90, f105, f105
# with RIGHT held and f150, as palette indices, row by row, each of the size in the json.
#
#   julia --project=jutari tools/xai_study/ground_truth/joystick_reference_census.jl OUTDIR GAME...
import JSON
include(joinpath(@__DIR__, "..", "common", "gameplay_state.jl"))
using .GameplayState: gameplay_actions, boot_gameplay, candidates_path_for,
                      candidate_ram_indices, XAI_SCORED
using .GameplayState.OracleIntervene: build_pong_causes, run_intervention
using .GameplayState.OracleIntervene.JutariOracle: continue_from, snapshot
using JuTari
using JuTari.Env: env_step!, get_ram

const PREFIX, HORIZON, LONG = 90, 15, 60
const FLOOR = 0.5
# (name, address mask, value) on the 13-bit address the bus trace records:
# RIOT I/O read = A12=0, A9=1, A7=1, A2=0; TIA read = A12=0, A7=0, register in A3-A0.
const INPUT_PORTS = (("SWCHA", 0x1287, 0x0280), ("SWCHB", 0x1287, 0x0282),
                     ("INPT0", 0x108F, 0x0008), ("INPT1", 0x108F, 0x0009),
                     ("INPT2", 0x108F, 0x000A), ("INPT3", 0x108F, 0x000B),
                     ("INPT4", 0x108F, 0x000C), ("INPT5", 0x108F, 0x000D))
const LONG_HOLDS = (("NOOP", 0), ("FIRE", 1), ("RIGHT", 3), ("LEFT", 4))

ndiff_ram(s, r) = count(s.ram .!= r.ram)
ndiff_px(s, r) = count(s.screen .!= r.screen)

"""Step two copies of `cp` side by side, one with `rec` (the recorded actions) and one with
`alt`. Returns the first stream frame (PREFIX + t) whose RAM differs, 0 if none, and the two
final snapshots."""
function lockstep(cp, rec, alt)
    a = deepcopy(cp); b = deepcopy(cp); fd = 0
    for t in eachindex(rec)
        env_step!(a, Int(rec[t])); env_step!(b, Int(alt[t]))
        fd == 0 && collect(get_ram(a)) != collect(get_ram(b)) && (fd = PREFIX + t)
    end
    return fd, snapshot(b, length(alt)), snapshot(a, length(rec))
end

"""Boot, then replay `actions` with the bus trace on; per-frame read counts of each input
port, and the final snapshot (to check that tracing did not change the run)."""
function input_reads(game, actions)
    env = boot_gameplay(game, actions, 0)
    counts = Dict{String,Vector{Int}}(n => Int[] for (n, _, _) in INPUT_PORTS)
    JuTari.Bus.trace_enable!()
    try
        for a in actions
            env_step!(env, Int(a))
            ev = JuTari.Bus.trace_take!()
            for (n, m, v) in INPUT_PORTS
                push!(counts[n], count(e -> e[1] === :peek && (Int(e[5]) & m) == v, ev))
            end
        end
    finally
        JuTari.Bus.trace_disable!()
    end
    return counts, snapshot(env, length(actions))
end

function census(game::AbstractString, outdir::AbstractString)
    t0 = time()
    actions = gameplay_actions(game; prefix = PREFIX, horizon = HORIZON, seed = 0)
    along = gameplay_actions(game; prefix = PREFIX, horizon = LONG, seed = 0)
    along[1:PREFIX + HORIZON] == actions || error("$game: the extended stream does not extend the shared one")
    cand = candidates_path_for(game)
    cand === nothing && error("$game: no candidates file")
    cp = boot_gameplay(game, actions, PREFIX)
    at90 = continue_from(cp, Int[])
    causes = build_pong_causes(cand, at90)
    cand_indices = [idx for (idx, _) in candidate_ram_indices(cand)]
    isempty(cand_indices) && error("$game: no candidate bytes")
    labelled = unique(cand_indices)
    tail = Int.(actions[PREFIX + 1 : PREFIX + HORIZON])
    base = continue_from(cp, tail)

    js = findall(c -> c.kind == "joystick", causes)
    length(js) == 1 && causes[js[1]].name == "joystick:RIGHT_hold" ||
        error("$game: expected one joystick cause joystick:RIGHT_hold, got $([causes[i].name for i in js])")
    j = js[1]
    others = [i for i in eachindex(causes) if i != j]
    snaps = [run_intervention(cp, actions, PREFIX, HORIZON, c) for c in causes]

    # position output: the shared testbed's read_y, n_changed_px against the recorded f105
    dpos = [Float64(ndiff_px(s, base)) for s in snaps]
    dens_new = count(>(FLOOR), dpos)
    dens_old = count(>(FLOOR), dpos[others])

    # value output: Phase-B pick_content_idx (first byte with the strictly largest max |Δ|)
    dbyte(s, idx) = abs(Float64(Int(s.ram[idx + 1])) - Float64(Int(base.ram[idx + 1])))
    function pick(cs)
        best_idx = cand_indices[1]; best_mv = -1.0
        for idx in cand_indices
            mv = maximum(dbyte(snaps[i], idx) for i in cs)
            if mv > best_mv; best_mv = mv; best_idx = idx; end
        end
        return best_idx, best_mv
    end
    pick_new, mv_new = pick(eachindex(causes))
    pick_old, mv_old = pick(others)

    # the 18 actions held for the window
    holds15 = Dict{String,Any}()
    for a in 0:17
        fd, s, rec = lockstep(cp, tail, fill(a, HORIZON))
        rec.ram == base.ram && rec.screen == base.screen || error("$game: lockstep recorded run differs")
        a == 3 && (s.ram == snaps[j].ram && s.screen == snaps[j].screen ||
                   error("$game: hold RIGHT differs from run_intervention of the joystick cause"))
        holds15[string(a)] = Dict("first_ram_diff_frame" => fd, "ram" => ndiff_ram(s, base),
                                  "labelled" => count(i -> s.ram[i + 1] != base.ram[i + 1], labelled),
                                  "pixels" => ndiff_px(s, base))
    end

    # four actions held for 60 frames, against the seed-0 stream extended to f150
    ltail = Int.(along[PREFIX + 1 : end])
    rec150 = continue_from(cp, ltail)
    holds60 = Dict{String,Any}()
    for (n, a) in LONG_HOLDS
        fd, s, _ = lockstep(cp, ltail, fill(a, LONG))
        holds60[n] = Dict("first_ram_diff_frame" => fd, "ram" => ndiff_ram(s, rec150),
                          "pixels" => ndiff_px(s, rec150))
    end

    # input-port reads, f1..f150
    reads, traced = input_reads(game, along)
    trace_ok = traced.ram == rec150.ram && traced.screen == rec150.screen
    win = PREFIX + 1 : PREFIX + HORIZON
    read_sums = Dict(n => Dict("f1_90" => sum(v[1:PREFIX]), "f91_105" => sum(v[win]),
                               "f106_150" => sum(v[PREFIX + HORIZON + 1 : end]))
                     for (n, v) in reads)

    res = Dict{String,Any}(
        "game" => game, "scored" => game in XAI_SCORED, "n_causes" => length(causes),
        "recorded_window_actions" => tail,
        "position" => Dict("joystick_delta" => dpos[j], "cause_density_with_joystick" => dens_new,
                           "cause_density_without_joystick" => dens_old,
                           "gate_with_joystick" => dens_new >= 4, "gate_without_joystick" => dens_old >= 4,
                           "deltas" => [[causes[i].name, dpos[i]] for i in eachindex(causes)]),
        "value" => Dict("content_byte_with_joystick" => pick_new, "max_delta_with_joystick" => mv_new,
                        "content_byte_without_joystick" => pick_old, "max_delta_without_joystick" => mv_old,
                        "content_byte_changes" => pick_new != pick_old,
                        "joystick_delta_on_new_byte" => dbyte(snaps[j], pick_new),
                        "joystick_delta_on_old_byte" => dbyte(snaps[j], pick_old)),
        "joystick_labelled_changed" => count(i -> snaps[j].ram[i + 1] != base.ram[i + 1], labelled),
        "n_labelled" => length(labelled),
        "recorded_activity_f90_f105" => Dict("ram" => ndiff_ram(base, at90), "pixels" => ndiff_px(base, at90)),
        "holds_15" => holds15, "holds_60" => holds60,
        "input_reads_per_frame" => reads, "input_reads" => read_sums, "trace_run_matches" => trace_ok,
        "screen_size" => collect(size(base.screen)), "seconds" => round(time() - t0; digits = 1))
    open(io -> JSON.print(io, res, 1), joinpath(outdir, "$(game).json"), "w")
    open(joinpath(outdir, "$(game)_screens.bin"), "w") do io
        for s in (at90.screen, base.screen, snaps[j].screen, rec150.screen)
            write(io, vec(permutedims(s)))
        end
    end
    println(game, ": joystick Δpos=", dpos[j], " density ", dens_old, "→", dens_new,
            " content byte ", pick_old, "→", pick_new, " Δvalue=", dbyte(snaps[j], pick_new),
            " SWCHA reads f91-105=", read_sums["SWCHA"]["f91_105"], " trace_ok=", trace_ok,
            " (", res["seconds"], " s)")
    return res
end

function census_main(args)
    length(args) >= 2 || error("usage: OUTDIR GAME...")
    outdir = args[1]; mkpath(outdir)
    failed = String[]
    for g in args[2:end]
        try
            census(g, outdir)
        catch e
            push!(failed, g)
            println(stderr, "FAILED ", g, ": ", sprint(showerror, e, catch_backtrace()))
        end
    end
    isempty(failed) || (println("failed: ", join(failed, " ")); exit(1))
end
census_main(ARGS)
