#!/usr/bin/env python3
"""p2_regress_compare.py — compare re-run Paper 2 records and aggregates with committed ones.

Second half of the regression check (p2_regress.sbatch runs the battery; see
p2_regress_check.md). `<dir>` is the checkout the runners wrote into: a git worktree or a
plain copy (e.g. `git archive <rev>` plus the re-run files). The committed side is read with
`git -C <repo> show <rev>:<path>`.

  # per-game records (JSON + sibling .npz) of the given games
  python3 p2_regress_compare.py records <dir> pong breakout ... [--repo R] [--rev REV] [--csv OUT]
  # aggregates regenerated in <dir> by compare/{leaderboard,uncertainty,position_bootstrap,
  # faithful_demo}.py, checked at the paper's precision (3 decimals, half-up)
  python3 p2_regress_compare.py aggregates <dir> [--repo R] [--rev REV] [files ...]

Records: every committed per-game record (tools/xai_study/phase{A,B,C}*/out/*.json whose
"game" is one of the games; pilot*, e2e_* and *summary* skipped). Run metadata is ignored:
timestamp, commit, where, and candidates_file (an absolute input path, so it names the
machine's checkout). Status per record:
  identical      every other field equal
  drift <d>      only numeric differences, all below 1e-6 (d = the largest)
  DIFF           a numeric difference >= 1e-6 or a non-numeric difference (listed)
  NOT REWRITTEN  the file is byte-identical to the committed one (the runner did not write it)
The sibling .npz arrays are compared too and reported in the detail column.
"""
import argparse, csv, io, json, math, os, re, subprocess, sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

PHASES = ("phaseA_kording", "phaseB_attribution", "phaseC_mechanistic")
IGNORE_RECORD = {"timestamp", "commit", "where", "candidates_file"}
IGNORE_AGGREGATE = {"timestamp", "commit", "generated", "generated_at", "where", "git_commit"}
AGGREGATES = ("leaderboard.json", "leaderboard_ci.json", "position_bootstrap.json",
              "faithful_demo.json")


def git_show(repo, rev, rel):
    return subprocess.run(["git", "-C", repo, "show", f"{rev}:{rel}"],
                          capture_output=True, check=True).stdout


def walk(old, new, path, diffs, ignore):
    """Collect (path, description, |delta| or inf) for every differing leaf."""
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new), key=str):
            p = f"{path}.{k}" if path else str(k)
            if k in ignore:
                continue
            if k not in old or k not in new:
                diffs.append((p, "missing in " + ("re-run" if k in old else "committed"), math.inf))
                continue
            walk(old[k], new[k], p, diffs, ignore)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            diffs.append((path, f"length {len(old)} -> {len(new)}", math.inf))
            return
        for i, (a, b) in enumerate(zip(old, new)):
            walk(a, b, f"{path}[{i}]", diffs, ignore)
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)) \
            and not isinstance(old, bool) and not isinstance(new, bool):
        if old == new or (isinstance(old, float) and isinstance(new, float)
                          and math.isnan(old) and math.isnan(new)):
            return
        diffs.append((path, f"{old!r} -> {new!r}", abs(float(new) - float(old))))
    elif old != new:
        diffs.append((path, f"{str(old)[:60]!r} -> {str(new)[:60]!r}", math.inf))


def npz_diff(repo, rev, rel, new_path):
    try:
        old_b = git_show(repo, rev, rel)
    except subprocess.CalledProcessError:
        return "no committed npz"
    if not os.path.exists(new_path):
        return "npz missing"
    old = np.load(io.BytesIO(old_b), allow_pickle=False)
    new = np.load(new_path, allow_pickle=False)
    if set(old.files) != set(new.files):
        return f"npz keys differ: {sorted(set(old.files) ^ set(new.files))}"
    worst, worst_key = 0.0, ""
    for k in old.files:
        a, b = old[k], new[k]
        if a.shape != b.shape:
            return f"npz {k} shape {a.shape} -> {b.shape}"
        if np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            continue
        if a.dtype.kind not in "fciub" or b.dtype.kind not in "fciub":
            return f"npz {k} differs (non-numeric)"
        d = float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
        if d > worst:
            worst, worst_key = d, k
    return "npz identical" if worst == 0 else f"npz max|d|={worst:.3g} ({worst_key})"


def triad(rec):
    t = (rec.get("extra") or {}).get("triad") or {}
    return {k: t.get(k) for k in ("F", "S", "M") if k in t}


def cmd_records(a):
    repo = a.repo or a.dir
    games = set(a.games)
    head = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", a.rev, "--",
                           *[f"tools/xai_study/{p}/out" for p in PHASES]],
                          capture_output=True, text=True, check=True).stdout.split()
    pat = re.compile(r"(^|_)(" + "|".join(map(re.escape, sorted(games))) + r")(_|\.)")
    rows, counts = [], {}
    for rel in sorted(head):
        b = os.path.basename(rel)
        if not b.endswith(".json") or b.startswith(("pilot", "e2e_")) or "summary" in b \
                or not pat.search(b):
            continue
        old_b = git_show(repo, a.rev, rel)
        old = json.loads(old_b)
        if not isinstance(old, dict) or old.get("game") not in games:
            continue
        new_path = os.path.join(a.dir, rel)
        new_b = open(new_path, "rb").read() if os.path.exists(new_path) else b""
        worst, detail, vnew, tnew = 0.0, "", None, {}
        if new_b == old_b or not new_b:
            status = "NOT REWRITTEN"
        else:
            new = json.loads(new_b)
            diffs = []
            walk(old, new, "", diffs, IGNORE_RECORD)
            worst = max((d[2] for d in diffs), default=0.0)
            status = "identical" if not diffs else (f"drift {worst:.2g}" if worst < 1e-6 else "DIFF")
            parts = []
            if old.get("arrays"):
                parts.append(npz_diff(repo, a.rev, os.path.join(os.path.dirname(rel), old["arrays"]),
                                      os.path.join(os.path.dirname(new_path), old["arrays"])))
            if triad(old) != triad(new):
                parts.append(f"triad {triad(old)} -> {triad(new)}")
            big = [d for d in diffs if d[2] >= 1e-6] or diffs
            parts += [f"{p}: {s}" for p, s, _ in big[:4]]
            if len(diffs) > 4:
                parts.append(f"... {len(diffs)} differing fields")
            detail = "; ".join(parts)
            vnew, tnew = new.get("value"), triad(new)
        key = "drift" if status.startswith("drift") else status
        counts[key] = counts.get(key, 0) + 1
        max_d = "non-numeric" if worst == math.inf else ("" if worst == 0 else f"{worst:.3g}")
        rows.append(dict(record=b[:-5], game=old.get("game"), status=status, max_abs_diff=max_d,
                         value_committed=old.get("value"), value_rerun=vnew,
                         F_committed=triad(old).get("F"), F_rerun=tnew.get("F"), detail=detail))
    w = max((len(r["record"]) for r in rows), default=10)
    for r in rows:
        print(f"{r['record']:<{w}}  {r['status']:<14}  {r['detail']}")
    print()
    for g in sorted(games):
        c = {}
        for r in rows:
            if r["game"] == g:
                k = "drift" if r["status"].startswith("drift") else r["status"]
                c[k] = c.get(k, 0) + 1
        print(f"{g:<16} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("summary:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
          f"(of {len(rows)} committed records at {a.rev})")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["record"],
                                lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
        print("wrote", a.csv)
    return 1 if counts.get("NOT REWRITTEN") else 0


def r3(x):
    return Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def cmd_aggregates(a):
    repo = a.repo or a.dir
    files = a.files or [f"tools/xai_study/compare/out/{f}" for f in AGGREGATES]
    changed_total = 0
    for rel in files:
        old = json.loads(git_show(repo, a.rev, rel))
        new = json.load(open(os.path.join(a.dir, rel)))
        diffs = []
        walk(old, new, "", diffs, IGNORE_AGGREGATE)
        num = [d for d in diffs if d[2] != math.inf]
        other = [d for d in diffs if d[2] == math.inf]
        at3 = [(p, s) for p, s, _ in num if r3(s.split(" -> ")[0]) != r3(s.split(" -> ")[1])]
        changed_total += len(at3)
        print(f"== {rel}: {len(num)} numeric values differ (largest |d| = "
              f"{max((d[2] for d in num), default=0):.3g}), {len(at3)} change at 3 decimals, "
              f"{len(other)} non-numeric differences")
        for p, s in at3:
            print("   3 dp:", p, s)
        kinds = {}
        for p, s, _ in other:
            kinds.setdefault(re.sub(r"\[\d+\]", "[]", p), []).append(s)
        for p, ss in kinds.items():
            print(f"   non-numeric: {p} x{len(ss)}, e.g. {ss[0]}")
    print("values changed at 3 decimals:", changed_total)
    return 1 if changed_total else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("records", "aggregates"):
        s = sub.add_parser(name)
        s.add_argument("dir", help="checkout holding the re-run files")
        s.add_argument("--repo", help="git repository for the committed side (default: dir)")
        s.add_argument("--rev", default="HEAD", help="committed revision (default: HEAD)")
        if name == "records":
            s.add_argument("games", nargs="+")
            s.add_argument("--csv", help="also write one row per record to this CSV")
        else:
            s.add_argument("files", nargs="*", help="repo-relative JSON files (default: the four aggregates)")
    a = ap.parse_args()
    sys.exit(cmd_records(a) if a.cmd == "records" else cmd_aggregates(a))


if __name__ == "__main__":
    main()
