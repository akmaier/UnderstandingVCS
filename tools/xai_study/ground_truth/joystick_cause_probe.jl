# joystick_cause_probe.jl — what a joystick intervention does at the Paper-2 shared state.
#
# The oracle's only joystick cause is do(action[91] := RIGHT) (oracle_intervene.jl
# run_intervention). The shared seed-0 action stream already holds RIGHT (3) at that
# frame, so the cause is an identity. This probe re-runs the exact machine from the same
# f90 checkpoint to f105 with other joystick interventions and counts changed RAM cells,
# changed labelled cells and changed pixels at f105, relative to the recorded run.
#
#   julia --project=jutari tools/xai_study/ground_truth/joystick_cause_probe.jl OUT.json GAME...
import JSON
include(joinpath(@__DIR__, "..", "common", "gameplay_state.jl"))
using .GameplayState: gameplay_actions, boot_gameplay, candidates_path_for, candidate_ram_indices
using .GameplayState.OracleIntervene.JutariOracle: continue_from

const PREFIX, HORIZON = 90, 15

function probe(game)
    actions = gameplay_actions(game; prefix = PREFIX, horizon = HORIZON, seed = 0)
    cp = boot_gameplay(game, actions, PREFIX)
    tail = actions[PREFIX+1:PREFIX+HORIZON]
    base = continue_from(cp, tail)
    labelled = [i for (i, _) in candidate_ram_indices(candidates_path_for(game))]
    once(a) = vcat([a], tail[2:end])
    runs = Dict{String,Vector{Int}}("frame91=$a" => once(a) for a in 0:17)
    for (n, a) in (("NOOP", 0), ("FIRE", 1), ("UP", 2), ("RIGHT", 3), ("LEFT", 4), ("DOWN", 5))
        runs["hold=$n"] = fill(a, HORIZON)
    end
    out = Dict{String,Any}("recorded_action_91" => tail[1], "n_labelled" => length(labelled))
    for (name, t) in runs
        s = continue_from(cp, t)
        out[name] = Dict("ram" => count(s.ram .!= base.ram),
                         "labelled" => count(i -> s.ram[i+1] != base.ram[i+1], labelled),
                         "pixels" => count(s.screen .!= base.screen))
    end
    return out
end

function probe_main(args)
    res = Dict{String,Any}()
    for g in args[2:end]
        res[g] = probe(g)
        println(g, " recorded=", res[g]["recorded_action_91"], "  RIGHT@91: ", res[g]["frame91=3"],
                "  NOOP@91: ", res[g]["frame91=0"], "  hold LEFT: ", res[g]["hold=LEFT"])
        open(io -> JSON.print(io, res, 1), args[1], "w")
    end
end
probe_main(ARGS)
