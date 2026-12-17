"""Offline comparison of all completed development filter runs."""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_pilot

def pct(x):
    return "n/a" if x is None else f"{x*100:.1f}%"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth", type=Path, default=OUTPUTS/"development"/"private_manifest.csv")
    ap.add_argument("--output", type=Path, default=OUTPUTS/"filter_comparison")
    ap.add_argument("--run", type=Path, action="append", default=None,
                    help="Explicit run folder; repeat this option for multiple runs.")
    args = ap.parse_args()
    if not args.truth.is_file():
        raise FileNotFoundError(args.truth)
    runs = args.run or sorted(
        p for p in OUTPUTS.glob("gemini-*development*")
        if p.is_dir() and (p/"run_config.json").is_file() and "seed" not in p.name.lower()
    )
    if not runs:
        raise RuntimeError(f"No development run folders found under {OUTPUTS}")
    rows, skipped = [], []
    for run in runs:
        try:
            summary, _ = evaluate_pilot.evaluate(run, args.truth)
            if summary["samples_per_variant"] != 30:
                raise ValueError(f"Expected 30 images, got {summary['samples_per_variant']}")
            for condition, r in summary["variants"].items():
                rows.append({
                    "condition": condition,
                    "correct": r["correct_label_decisions"],
                    "decisions": r["label_decisions"],
                    "label_accuracy": r["label_accuracy"],
                    "exact": r["exact_match_count"],
                    "images": r["images"],
                    "macro_f1": r["macro_f1"],
                    "binary_accuracy": r["binary"]["accuracy"],
                    "balanced_binary_accuracy": r["binary"]["balanced_accuracy"],
                    "run": Path(run).name,
                })
        except Exception as e:
            skipped.append((Path(run).name, str(e)))

    # Collapse repeated condition names only when all displayed metrics match.
    grouped = {}
    for r in rows:
        grouped.setdefault(r["condition"], []).append(r)
    final = []
    metric_keys = ("correct", "decisions", "label_accuracy", "exact", "images",
                   "macro_f1", "binary_accuracy", "balanced_binary_accuracy")
    for condition, group in grouped.items():
        signatures = {tuple(x[k] for k in metric_keys) for x in group}
        if len(signatures) == 1:
            x = group[0].copy()
            x["source_runs"] = "; ".join(y["run"] for y in group)
            final.append(x)
        else:
            for y in group:
                x = y.copy()
                x["condition"] = f'{condition} [{x["run"]}]'
                x["source_runs"] = x["run"]
                final.append(x)
    final.sort(key=lambda x: (x["macro_f1"], x["correct"]/x["decisions"],
                              x["exact"]/x["images"]), reverse=True)
    if not final:
        raise RuntimeError("No complete 30-image development results found. " +
                           "; ".join(f"{n}: {e}" for n, e in skipped))

    args.output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Filter comparison — development results", "",
        "Offline recalculation from saved predictions; no Gemini/API requests.",
        "Development diagnostics only; not independent final-test results.", "",
        "| Condition | Correct class decisions | Exact label sets | Macro-F1 | Binary accuracy | Balanced binary accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"
    ]
    for x in final:
        lines.append(
            f'| {x["condition"]} | {x["correct"]}/{x["decisions"]} ({pct(x["label_accuracy"])}) '
            f'| {x["exact"]}/{x["images"]} | {x["macro_f1"]:.3f} '
            f'| {pct(x["binary_accuracy"])} | {pct(x["balanced_binary_accuracy"])} |'
        )
    lines += ["", "## Source runs", ""]
    lines += [f'- **{x["condition"]}:** `{x["source_runs"]}`' for x in final]
    if skipped:
        lines += ["", "## Skipped runs", ""]
        lines += [f"- `{n}` — {e}" for n, e in skipped]
    md = "\n".join(lines) + "\n"
    (args.output/"filter_comparison.md").write_text(md, encoding="utf-8")
    fields = ["condition", "correct", "decisions", "label_accuracy", "exact", "images",
              "macro_f1", "binary_accuracy", "balanced_binary_accuracy", "source_runs"]
    with (args.output/"filter_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for x in final: w.writerow({k: x.get(k) for k in fields})
    (args.output/"filter_comparison.json").write_text(
        json.dumps({"rows": final, "skipped_runs": skipped}, indent=2), encoding="utf-8")
    print(md)
    print(f"Saved: {args.output/'filter_comparison.md'}")
    print(f"Saved: {args.output/'filter_comparison.csv'}")
    print(f"Saved: {args.output/'filter_comparison.json'}")

if __name__ == "__main__":
    main()
