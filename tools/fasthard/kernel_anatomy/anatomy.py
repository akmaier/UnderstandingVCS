"""Kernel anatomy of the FASTHARD batched engine (fast/batch.py) from its optimized HLO.

Compiles `make_batched_rollout` (CPU backend; no GPU here), dumps the optimized
HLO text, and classifies the top-level instructions of the outer instruction-step
`while` body (= one batched instruction step at unroll 1) and of the control-flow
computations nested in it (conds: catch-up redo, frame end; whiles: render chunks).
A "kernel" is a top-level instruction of a control computation other than
parameter / get-tuple-element / tuple / constant / bitcast (on the XLA GPU
backend each such instruction is one thunk: a kernel launch, a memcpy, or a
while/conditional with a device->host predicate copy).

For every kernel: category (from the ops inside a fusion), bytes read+written
(operand + result shapes), and the innermost jaxtari/fast/*.py source line of
its metadata. Output: a markdown summary on stdout and a JSON file.

  JAX_PLATFORMS=cpu jaxtari/.venv/bin/python tools/fasthard/kernel_anatomy/anatomy.py \
      --game seaquest --batch 256 --mode hash --out tools/fasthard/kernel_anatomy/b256_hash
  # or re-analyse an existing dump:  --hlo /tmp/x.hlo
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

TRIVIAL = {"parameter", "get-tuple-element", "tuple", "constant", "bitcast", "after-all",
           "opt-barrier", "partition-id", "replica-id"}
DT_BYTES = {"pred": 1, "s8": 1, "u8": 1, "s16": 2, "u16": 2, "s32": 4, "u32": 4, "f32": 4,
            "s64": 8, "u64": 8, "f64": 8, "bf16": 2, "f16": 2}
SHAPE_RE = re.compile(r"\b(pred|[su](?:8|16|32|64)|f(?:16|32|64)|bf16)\[([0-9,]*)\]")
COMP_RE = re.compile(r"^(ENTRY )?%?([\w.\-]+) \(.*\) -> .* \{$")
INSTR_RE = re.compile(r"^\s+(?:ROOT )?%?([\w.\-]+) = (.+?) ([a-z][a-z0-9\-]*)\((.*)$")


def shape_bytes(s: str) -> int:
    tot = 0
    for dt, dims in SHAPE_RE.findall(s):
        n = 1
        for d in dims.split(","):
            if d:
                n *= int(d)
        tot += n * DT_BYTES[dt]
    return tot


def parse(text: str):
    lines = text.split("\n")
    files, funcs, locs, frames = {}, {}, {}, {}
    sect = None
    comps, cur, entry = {}, None, None
    for ln in lines:
        if ln in ("FileNames", "FunctionNames", "FileLocations", "StackFrames"):
            sect = ln
            continue
        if sect and ln and ln[0].isdigit():
            i, rest = ln.split(" ", 1)
            i = int(i)
            if sect == "FileNames":
                files[i] = rest.strip('"')
            elif sect == "FunctionNames":
                funcs[i] = rest.strip('"')
            elif sect == "FileLocations":
                d = dict(re.findall(r"(\w+)=(\d+)", rest))
                locs[i] = (int(d["file_name_id"]), int(d["function_name_id"]), int(d["line"]))
            elif sect == "StackFrames":
                d = dict(re.findall(r"(\w+)=(\d+)", rest))
                frames[i] = (int(d["file_location_id"]), int(d["parent_frame_id"]))
            continue
        m = COMP_RE.match(ln)
        if m:
            sect = None
            cur = m.group(2)
            comps[cur] = []
            if m.group(1):
                entry = cur
            continue
        if cur is None:
            continue
        if ln == "}":
            cur = None
            continue
        m = INSTR_RE.match(ln)
        if m:
            name, shape, op, rest = m.groups()
            attrs = dict(re.findall(r"(calls|condition|body|to_apply|true_computation|"
                                    r"false_computation)=%?([\w.\-]+)", rest))
            bc = re.search(r"branch_computations=\{([^}]*)\}", rest)
            if bc:
                attrs["branches"] = [x.strip().lstrip("%") for x in bc.group(1).split(",")]
            sf = re.search(r"stack_frame_id=(\d+)", rest)
            opn = re.search(r'op_name="([^"]*)"', rest)
            depth = 0
            args = ""
            for ch in rest:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        break
                    depth -= 1
                args += ch
            operands = re.findall(r"%([\w.\-]+)", args)
            comps[cur].append(dict(name=name, shape=shape, op=op, attrs=attrs,
                                   operands=operands, sf=int(sf.group(1)) if sf else None,
                                   op_name=opn.group(1) if opn else ""))
    return comps, entry, files, funcs, locs, frames


def frame_chain(sf, files, funcs, locs, frames):
    out, seen = [], set()
    while sf and sf in frames and sf not in seen:
        seen.add(sf)
        loc, parent = frames[sf]
        fi, fu, line = locs[loc]
        out.append((files[fi], funcs[fu], line))
        if parent == sf:
            break
        sf = parent
    return out          # innermost first


def fast_src(chain):
    for f, fu, line in chain:
        if "/jaxtari/fast/" in f:
            return f"{Path(f).name}:{line} ({fu.split('.<locals>.')[-1]})"
    if chain:
        f, fu, line = chain[0]
        return f"{Path(f).name}:{line}"
    return "(no source: XLA-inserted)"


GROUPS = [  # (file suffix, function name or None, group) -- first match wins
    ("cpu.py", None, "CPU: decode / address / ALU selects (cpu.py)"),
    ("bus.py", "access", "CPU: per-slot state select (bus.access, 7 slots x changed fields)"),
    ("bus.py", None, "CPU: bus peek/poke region decode + RAM read/write (bus.py)"),
    ("cart.py", None, "CPU: ROM fetch / mapper (cart.py)"),
    ("riot.py", None, "CPU: RIOT read/write (riot.py)"),
    ("tia_timing.py", "tia_read", "CPU: TIA register read (tia_timing.tia_read)"),
    ("tia_timing.py", "cx_catch_up", "CPU: collision catch-up lookup (cx_catch_up)"),
    ("tia_timing.py", "tia_write_fields", "CPU: TIA write timing effects (tia_write_fields)"),
    ("tia.py", "tia_write_render_fields", "CPU: TIA write render effects (queue, HMOVE, RES*)"),
    ("tia.py", "_i", "CPU: TIA write render effects (queue, HMOVE, RES*)"),
    ("tia_timing.py", "advance_timing", "post-step: TIA timing advance (advance_timing)"),
    ("tia_timing.py", "line_ends", "post-step: line-end test (line_ends)"),
    ("tia.py", None, "render: scanline renderer (render_line_core & co)"),
    ("batch.py", "f", "step: per-lane select of the whole state (_tree_where)"),
    ("batch.py", "row_hash", "render: row hash"),
    ("batch.py", "body", "step: batch.py body (flip, bookkeeping, gathers/scatters)"),
    ("batch.py", None, "step: batch.py other"),
]


def group_of(chain):
    if not chain:
        return "XLA-inserted (no source: copies, broadcasts, layout)"
    f, fu, line = chain[0]
    fn = fu.split(".<locals>.")[-1]
    for suf, func, g in GROUPS:
        if f.endswith(suf) and (func is None or fn == func):
            return g
    return f"other: {Path(f).name}:{fn}"


def fused_ops(comps, cname, acc=None):
    acc = collections.Counter() if acc is None else acc
    for ins in comps.get(cname, []):
        acc[ins["op"]] += 1
        if ins["op"] == "fusion" and "calls" in ins["attrs"]:
            fused_ops(comps, ins["attrs"]["calls"], acc)
    return acc


def classify(ins, comps):
    op = ins["op"]
    if op != "fusion":
        return {"while": "while (loop)", "conditional": "conditional",
                "copy": "copy", "sort": "sort", "scatter": "scatter",
                "gather": "gather", "dynamic-update-slice": "dynamic-update-slice",
                "reduce": "reduce"}.get(op, op)
    ops = fused_ops(comps, ins["attrs"].get("calls", ""))
    if ops["sort"]:
        return "fusion: sort"
    if ops["scatter"]:
        return "fusion: scatter"
    if ops["dynamic-update-slice"]:
        return "fusion: dynamic-update-slice"
    if ops["gather"]:
        return "fusion: gather (+elementwise)"
    if ops["reduce"] and "pred[]" in ins["shape"].replace("{}", "") and ins["shape"].startswith("pred[]"):
        return "fusion: reduce to scalar (jnp.any)"
    if ops["reduce"]:
        return "fusion: reduce"
    if ops["dynamic-slice"]:
        return "fusion: dynamic-slice (+elementwise)"
    if ops["concatenate"]:
        return "fusion: concatenate"
    return "fusion: elementwise"


def analyse(text, label):
    comps, entry, files, funcs, locs, frames = parse(text)
    shapes = {c: {i["name"]: i["shape"] for i in ins} for c, ins in comps.items()}

    def kernels(cname):
        res = []
        for ins in comps[cname]:
            if ins["op"] in TRIVIAL:
                continue
            chain = frame_chain(ins["sf"], files, funcs, locs, frames)
            out_b = shape_bytes(ins["shape"])
            cat = classify(ins, comps)
            in_b = 0
            for o in ins["operands"]:
                ob = shape_bytes(shapes[cname].get(o, ""))
                # indexed access (gather / scatter / dynamic slice / update) touches
                # about as many bytes of a big operand as the result has, not all of it
                if any(w in cat for w in ("gather", "scatter", "dynamic")) and ob > 4 * out_b:
                    ob = out_b
                in_b += ob
            if ins["op"] in ("while", "conditional"):
                in_b = out_b = 0          # aliased loop carry, no traffic of its own
            res.append(dict(name=ins["name"], op=ins["op"], cat=cat,
                            src=fast_src(chain), group=group_of(chain), bytes_in=in_b, bytes_out=out_b,
                            shape=ins["shape"][:80], attrs=ins["attrs"]))
        return res

    # outer instruction-step loop = the while in ENTRY with the largest body
    whiles = [i for i in comps[entry] if i["op"] == "while"]
    main = max(whiles, key=lambda i: len(comps[i["attrs"]["body"]]))
    body, cond = main["attrs"]["body"], main["attrs"]["condition"]
    report = dict(label=label, n_computations=len(comps), body=body,
                  n_fusion_instrs_total=sum(1 for c in comps.values() for i in c
                                            if i["op"] == "fusion"))
    sections = {}

    def walk(cname, title, depth=0):
        ks = kernels(cname)
        sections[title] = ks
        for k in ks:
            a = k["attrs"]
            if k["op"] == "while":
                walk(a["condition"], f"{title} > while {k['name']} [{k['src']}] cond", depth + 1)
                walk(a["body"], f"{title} > while {k['name']} [{k['src']}] body", depth + 1)
            elif k["op"] == "conditional":
                br = a.get("branches") or [a.get("true_computation"), a.get("false_computation")]
                for j, b in enumerate(br):
                    if b:
                        walk(b, f"{title} > cond {k['name']} [{k['src']}] branch {j}", depth + 1)
    walk(cond, "step: loop condition")
    walk(body, "step: body")
    report["sections"] = {t: dict(
        n=len(ks), bytes=sum(k["bytes_in"] + k["bytes_out"] for k in ks),
        by_cat=collections.Counter(k["cat"] for k in ks).most_common(),
        by_src=collections.Counter(k["src"] for k in ks).most_common(),
        by_group=collections.Counter(k["group"] for k in ks).most_common(),
        group_cat=collections.Counter(f"{k['group']} | {k['cat']}" for k in ks).most_common(),
        group_bytes={g: sum(k["bytes_in"] + k["bytes_out"] for k in ks if k["group"] == g)
                     for g in {k["group"] for k in ks}},
        by_cat_src=collections.Counter(f"{k['cat']} @ {k['src']}" for k in ks).most_common(),
        top_bytes=sorted(((k["bytes_in"] + k["bytes_out"], k["cat"], k["src"], k["shape"])
                          for k in ks), reverse=True)[:12])
        for t, ks in sections.items()}
    return report


def build_hlo(game, B, mode, unroll, conds):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from common import load_state  # noqa: PLC0415
    from jaxtari.fast.batch import make_batched_rollout  # noqa: PLC0415
    S0, rom, kind, cfg = load_state(game)
    SB = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), S0)
    acts = jnp.zeros((B, 2), jnp.int32)
    roll = make_batched_rollout(rom, kind, cfg, mode=mode, unroll=unroll, conds=conds)
    c = jax.jit(lambda s, a: roll(s, a)["ram"]).lower(SB, acts).compile()
    return c.as_text(), c.memory_analysis()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--mode", default="hash")
    ap.add_argument("--unroll", type=int, default=1)
    ap.add_argument("--no-conds", action="store_true")
    ap.add_argument("--hlo", default=None, help="analyse this HLO text instead of compiling")
    ap.add_argument("--out", default=None, help="prefix for .json (and .hlo if compiled)")
    args = ap.parse_args()
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    mem = None
    if args.hlo:
        text = Path(args.hlo).read_text()
    else:
        text, mem = build_hlo(args.game, args.batch, args.mode, args.unroll, not args.no_conds)
        if args.out:
            Path(args.out + ".hlo.txt").write_text(text)
    label = f"{args.game} B={args.batch} mode={args.mode} unroll={args.unroll} conds={not args.no_conds}"
    rep = analyse(text, label)
    if mem is not None:
        rep["memory"] = dict(temp=mem.temp_size_in_bytes, args=mem.argument_size_in_bytes,
                             out=mem.output_size_in_bytes)
    print(f"# {label}\n")
    print(f"computations {rep['n_computations']}, fusion instructions in module "
          f"{rep['n_fusion_instrs_total']}, memory {rep.get('memory')}\n")
    for t, s in rep["sections"].items():
        print(f"## {t}: {s['n']} kernels, {s['bytes'] / 1e6:.2f} MB operand+result")
        for c, n in s["by_cat"]:
            print(f"  {n:4d}  {c}")
        print("  -- by source (innermost fast/*.py frame)")
        for c, n in s["by_src"][:25]:
            print(f"  {n:4d}  {c}")
        print("  -- by group (innermost source frame)")
        for c, n in s["by_group"]:
            print(f"  {n:4d}  {s['group_bytes'][c] / 1e6:7.2f} MB  {c}")
        print("  -- group | category")
        for c, n in s["group_cat"][:45]:
            print(f"  {n:4d}  {c}")
        print("  -- largest by bytes")
        for b, c, src, sh in s["top_bytes"][:6]:
            print(f"  {b / 1e6:8.2f} MB  {c} @ {src}  {sh}")
        print()
    if args.out:
        Path(args.out + ".json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
