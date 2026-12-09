"""Aggregate finished runs into a Markdown results table (standard library only).

    python scripts/collect_results.py [--runs runs] [--out docs/results.md] [--csv file.csv] [--reference NAME]

Every `summary.json` below `--runs` is one (run, seed). Runs are grouped by
(dataset, student, name) as written *in* the summary, and each group shows the mean and
sample standard deviation over its seeds. `acc` is the last epoch's test accuracy
(no best-on-test selection). Directories with a `metrics.jsonl` but no `summary.json`
are listed as incomplete.
"""
import argparse
import csv
import json
import math
import os
import sys

DASH = "—"
MODE_ORDER = ["e2e", "e2e_kd", "local", "local_kd"]
REQUIRED = ("name", "dataset", "student")
COLUMNS = ["run", "mode", "teacher", "seeds", "acc", "Δ e2e", "acc per block",
           "step_ms", "teacher_ms", "peak_mem_mb", "params inf. (M)", "epochs"]


def _warn(msg):
    print(f"warning: {msg}", file=sys.stderr)


def _num(v):
    """A finite float, or None for null / missing / non-numeric values."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def mean(values):
    vals = [x for x in map(_num, values) if x is not None]
    return sum(vals) / len(vals) if vals else None


def sample_std(values):
    """Sample standard deviation (n - 1); None with fewer than two values."""
    vals = [x for x in map(_num, values) if x is not None]
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _last_metrics(path):
    """Last parseable JSON line of a metrics.jsonl (a crashed run may leave a partial line)."""
    last = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                last = rec
    return last


def load_runs(runs_dir):
    """-> (summaries, incomplete). `incomplete` = [{"path", "epoch", "acc"}] for directories
    holding metrics.jsonl without summary.json."""
    summaries, incomplete = [], []
    if not os.path.isdir(runs_dir):
        return summaries, incomplete
    for root, dirs, files in os.walk(runs_dir):
        dirs.sort()
        rel = os.path.relpath(root, runs_dir)
        if "summary.json" in files:
            path = os.path.join(root, "summary.json")
            try:
                with open(path, encoding="utf-8") as f:
                    s = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                _warn(f"skipping unreadable {path}: {e}")
                continue
            missing = [k for k in REQUIRED if not isinstance(s, dict) or s.get(k) is None]
            if missing:
                _warn(f"skipping {path}: missing {', '.join(missing)}")
                continue
            s["_path"] = rel
            summaries.append(s)
        elif "metrics.jsonl" in files:
            last = _last_metrics(os.path.join(root, "metrics.jsonl")) or {}
            incomplete.append({"path": rel, "epoch": last.get("epoch"), "acc": last.get("acc")})
    return summaries, incomplete


def _mode_rank(mode):
    return MODE_ORDER.index(mode) if mode in MODE_ORDER else len(MODE_ORDER)


def _student_label(s):
    """Student architecture, number of layers (if set in the config) and number of local blocks,
    e.g. 'vgg L=8 K=4', so that every network/split gets its own section and end-to-end reference."""
    label = str(s["student"])
    kwargs = ((s.get("config") or {}).get("student") or {}).get("kwargs") or {}
    if isinstance(kwargs, dict) and isinstance(kwargs.get("widths"), list):
        label += f" L={len(kwargs['widths'])}"          # number of layers, when not the default
    blocks = s.get("acc_blocks")
    return f"{label} K={len(blocks)}" if isinstance(blocks, list) and blocks else label


def build_groups(summaries, reference=None):
    """Group summaries by (dataset, student, name), aggregate over seeds, attach the delta
    to the reference, and sort. -> list of dicts with raw (unformatted) values."""
    by_key = {}
    for s in summaries:
        by_key.setdefault((str(s["dataset"]), _student_label(s), str(s["name"])), []).append(s)
    groups = []
    for (dataset, student, name), runs in by_key.items():
        seeds = [r.get("seed") for r in runs]
        dup = {x for x in seeds if x is not None and seeds.count(x) > 1}
        if dup:
            _warn(f"{dataset}/{student}/{name}: duplicate seeds {sorted(dup)} "
                  f"({', '.join(r['_path'] for r in runs)})")
        modes = sorted({str(r.get("mode")) for r in runs if r.get("mode") is not None})
        if len(modes) > 1:
            _warn(f"{dataset}/{student}/{name}: runs disagree on mode {modes}")
        teachers = sorted({str(r["teacher"].get("name")) for r in runs
                           if isinstance(r.get("teacher"), dict) and r["teacher"].get("name")})
        blocks = [r.get("acc_blocks") for r in runs if isinstance(r.get("acc_blocks"), list)]
        n_blocks = max((len(b) for b in blocks), default=0)
        epochs = sorted({int(e) for e in (_num(r.get("epochs")) for r in runs) if e is not None})
        groups.append({
            "dataset": dataset, "student": student, "name": name,
            "mode": "/".join(modes) if modes else None,
            "teacher": "/".join(teachers) if teachers else None,
            "teacher_acc": mean(r.get("teacher_acc") for r in runs),
            "n_seeds": len(runs),
            "acc_mean": mean(r.get("acc") for r in runs),
            "acc_std": sample_std(r.get("acc") for r in runs),
            "acc_blocks": [mean(b[i] for b in blocks if i < len(b)) for i in range(n_blocks)],
            "step_ms": mean(r.get("step_ms") for r in runs),
            "teacher_ms": mean(r.get("teacher_ms") for r in runs),
            "peak_mem_mb": mean(r.get("peak_mem_mb") for r in runs),
            "params_inference_m": mean(r.get("params_inference_m") for r in runs),
            "epochs": "/".join(map(str, epochs)) if epochs else None,
        })
    for g in groups:
        same = [o for o in groups if (o["dataset"], o["student"]) == (g["dataset"], g["student"])]
        cands = [o for o in same if (o["name"] == reference if reference else o["mode"] == "e2e")]
        ref = cands[0] if len(cands) == 1 else None
        g["reference"] = ref["name"] if ref else None
        g["delta"] = (g["acc_mean"] - ref["acc_mean"]
                      if ref and g["acc_mean"] is not None and ref["acc_mean"] is not None else None)
    groups.sort(key=lambda g: (g["dataset"], g["student"], _mode_rank(g["mode"]), g["name"]))
    return groups


def _fmt(v, digits=2, sign=False):
    if v is None:
        return DASH
    return f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"


def format_row(g):
    teacher = DASH if g["teacher"] is None else (
        g["teacher"] if g["teacher_acc"] is None else f"{g['teacher']} ({g['teacher_acc']:.2f})")
    acc = DASH if g["acc_mean"] is None else f"{g['acc_mean']:.2f} ± {_fmt(g['acc_std'])}"
    blocks = " / ".join(_fmt(b) for b in g["acc_blocks"]) or DASH
    return [g["name"], g["mode"] or DASH, teacher, str(g["n_seeds"]), acc,
            _fmt(g["delta"], sign=True), blocks, _fmt(g["step_ms"], 1), _fmt(g["teacher_ms"], 1),
            _fmt(g["peak_mem_mb"], 0), _fmt(g["params_inference_m"]), g["epochs"] or DASH]


def _md_table(header, rows):
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    lines = ["| " + " | ".join(map(esc, header)) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(esc, r)) + " |" for r in rows]
    return lines


def build_table(groups, incomplete, runs_dir="runs", reference=None):
    """-> the full Markdown document as a string."""
    ref_desc = f"the run named `{reference}`" if reference else "the `mode: e2e` run"
    out = [f"_Generated by `scripts/collect_results.py` from `{runs_dir}` — do not edit by hand._", "",
           f"acc = last-epoch test accuracy (%), mean ± sample std over seeds; "
           f"Δ e2e = difference of the mean to {ref_desc} of the same dataset and student "
           f"({DASH} if there is none or more than one). Timings are medians over epochs, averaged over seeds.", ""]
    sections = {}
    for g in groups:
        sections.setdefault((g["dataset"], g["student"]), []).append(g)
    for (dataset, student), gs in sections.items():
        out += [f"## {dataset} / {student}", ""] + _md_table(COLUMNS, [format_row(g) for g in gs]) + [""]
    if incomplete:
        rows = [[i["path"], DASH if _num(i["epoch"]) is None else str(int(i["epoch"])), _fmt(_num(i["acc"]))]
                for i in sorted(incomplete, key=lambda i: i["path"])]
        out += ["## Incomplete runs", "", "`metrics.jsonl` without `summary.json` (still running or crashed).", ""]
        out += _md_table(["run directory", "last epoch", "acc"], rows) + [""]
    return "\n".join(out)


def write_csv(groups, path):
    n_blocks = max((len(g["acc_blocks"]) for g in groups), default=0)
    header = ["dataset", "student", "name", "mode", "teacher", "teacher_acc", "n_seeds", "acc_mean", "acc_std",
              "delta", "reference"] + [f"acc_b{i}" for i in range(n_blocks)] + \
             ["step_ms", "teacher_ms", "peak_mem_mb", "params_inference_m", "epochs"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for g in groups:
            blocks = g["acc_blocks"] + [None] * (n_blocks - len(g["acc_blocks"]))
            row = [g[k] for k in header[:11]] + blocks + [g[k] for k in header[11 + n_blocks:]]
            w.writerow(["" if v is None else v for v in row])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="docs/results.md")
    ap.add_argument("--csv", default=None, help="also write one row per group (raw numbers)")
    ap.add_argument("--reference", default=None, help="run name to use as reference instead of mode e2e")
    args = ap.parse_args(argv)

    summaries, incomplete = load_runs(args.runs)
    if not summaries and not incomplete:
        print(f"No runs found under '{args.runs}' (no summary.json or metrics.jsonl); nothing written.")
        return 0
    groups = build_groups(summaries, args.reference)
    text = build_table(groups, incomplete, args.runs, args.reference)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out}", file=sys.stderr)
    if args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        write_csv(groups, args.csv)
        print(f"wrote {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
