"""Summary of joystick_reference_census.jl (todo.md 7.3).

    python3 tools/xai_study/ground_truth/joystick_reference_census_report.py \
        tools/xai_study/ground_truth/out/joystick_reference_census tools/xai_study/phaseB_attribution/out

Prints how many of the 44 scored games the held-RIGHT joystick cause changes at the position and
the value output, the gate with and without it (also for the 6 gate-rejected games), and the
diagnostics of the games where it changes neither. It first checks that the census built the
battery's state: the non-joystick true effects, the cause density and the content byte must equal
the occlusion records in the given directory. That check holds for the records before the
joystick repair is re-run (fcfaed1a); after the re-run the density and enduro's content byte
differ by design.
"""
import json, sys, glob, os
cdir, recdir = sys.argv[1], sys.argv[2]   # census dir, phaseB_attribution/out of the committed repo
REJ = ["crazy_climber", "pooyan", "time_pilot", "asteroids", "battle_zone", "star_gunner"]
rows = {}
for p in sorted(glob.glob(os.path.join(cdir, "*.json"))):
    d = json.load(open(p)); rows[d["game"]] = d
scored = sorted(g for g, d in rows.items() if d["scored"])
print(f"games: {len(rows)} (scored {len(scored)}, rejected {sorted(set(rows)-set(scored))})")

# --- cross-check vs committed records (harness parity) ---
bad = []
for g in scored:
    d = rows[g]
    rp = json.load(open(os.path.join(recdir, f"occlusion_{g}_position.json")))["extra"]
    rc = json.load(open(os.path.join(recdir, f"occlusion_{g}_content.json")))["extra"]
    old = {k: v for k, v in rp["oracle_abs_delta_per_cause"].items() if not k.startswith("joystick")}
    new = {k: v for k, v in d["position"]["deltas"] if not k.startswith("joystick")}
    if old != new: bad.append((g, "position deltas"))
    if rp["testbed"]["cause_density_above_floor"] != d["position"]["cause_density_without_joystick"]:
        bad.append((g, f"density rec {rp['testbed']['cause_density_above_floor']} vs {d['position']['cause_density_without_joystick']}"))
    if rc["content_ram_index"] != d["value"]["content_byte_without_joystick"]:
        bad.append((g, f"content byte rec {rc['content_ram_index']} vs {d['value']['content_byte_without_joystick']}"))
    if not d["trace_run_matches"]: bad.append((g, "trace run differs"))
print("cross-check vs committed records:", "all match" if not bad else bad)

# --- 7.3 counts on the 44 scored games ---
pos = [g for g in scored if rows[g]["position"]["joystick_delta"] > 0.5]
val_new = [g for g in scored if rows[g]["value"]["joystick_delta_on_new_byte"] > 0.5]
val_old = [g for g in scored if rows[g]["value"]["joystick_delta_on_old_byte"] > 0.5]
either = sorted(set(pos) | set(val_new))
byte_change = [g for g in scored if rows[g]["value"]["content_byte_changes"]]
lab = [g for g in scored if rows[g]["joystick_labelled_changed"] > 0]
anyram = [g for g in scored if rows[g]["holds_15"]["3"]["ram"] > 0]
print(f"\nposition output changed (|d|>0.5): {len(pos)}/44")
print(f"value output changed, new content byte: {len(val_new)}/44; on the old byte: {len(val_old)}/44")
print(f"either output: {len(either)}/44")
print(f"content byte changes because of the joystick: {len(byte_change)} {byte_change}")
print(f"labelled cell changed: {len(lab)}; any RAM changed by f105: {len(anyram)}")
neither = [g for g in scored if g not in either]
print(f"neither output ({len(neither)}): {neither}")

print("\n game              dpos  dens old>new  byte old>new  dval(new) lab  ram105  anyhold_ram  firstdiff(R)  reads SWCHA/INPT4/INPT0 f91-105")
for g in scored + [r for r in REJ if r in rows]:
    d = rows[g]; p = d["position"]; v = d["value"]; h = d["holds_15"]
    anyh = max(h[str(a)]["ram"] for a in range(18))
    rd = d["input_reads"]
    print(f" {g:17s} {p['joystick_delta']:6.0f}  {p['cause_density_without_joystick']:3d}>{p['cause_density_with_joystick']:<3d}"
          f"{'G' if p['gate_with_joystick'] else '-'}   {v['content_byte_without_joystick']:3d}>{v['content_byte_with_joystick']:<3d}"
          f"     {v['joystick_delta_on_new_byte']:6.0f}  {d['joystick_labelled_changed']:3d}  {h['3']['ram']:5d}  {anyh:5d}"
          f"        {h['3']['first_ram_diff_frame']:4d}       "
          f"{rd['SWCHA']['f91_105']:4d}/{rd['INPT4']['f91_105']:4d}/{rd['INPT0']['f91_105']:4d}"
          f"{'  *rej' if not d['scored'] else ''}")
print("\nrejected games, gate with/without joystick:")
for g in REJ:
    if g in rows:
        p = rows[g]["position"]
        print(f" {g}: density {p['cause_density_without_joystick']} -> {p['cause_density_with_joystick']}, gate {p['gate_without_joystick']} -> {p['gate_with_joystick']}, joystick dpos {p['joystick_delta']}")
print("\nno-effect games, diagnostics:")
for g in neither:
    d = rows[g]; h = d["holds_15"]; L = d["holds_60"]; rd = d["input_reads"]
    print(f" {g}: holds15 max ram {max(h[str(a)]['ram'] for a in range(18))}, max px {max(h[str(a)]['pixels'] for a in range(18))};"
          f" hold60 first diff " + ", ".join(f"{n}={L[n]['first_ram_diff_frame']}/{L[n]['pixels']}px" for n in L) +
          f"; recorded f90-105 ram {d['recorded_activity_f90_f105']['ram']} px {d['recorded_activity_f90_f105']['pixels']};"
          f" reads SWCHA {rd['SWCHA']['f1_90']}/{rd['SWCHA']['f91_105']}/{rd['SWCHA']['f106_150']}"
          f" INPT4 {rd['INPT4']['f1_90']}/{rd['INPT4']['f91_105']}/{rd['INPT4']['f106_150']}")
