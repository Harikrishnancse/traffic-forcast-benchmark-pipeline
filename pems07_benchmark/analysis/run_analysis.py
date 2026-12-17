"""Convenience wrapper: runs the three analysis steps in one go. Each step is also its own script:

    python analysis/export_results.py     predictions, window errors, training logs, run details -> CSV
    python analysis/aggregate_results.py  comparison.csv / comparison.md (needs the export first)
    python analysis/plot_results.py       figures (needs the export first)

Run from pems07_benchmark/:

    python analysis/run_analysis.py                          # latest finished run of every model
    python analysis/run_analysis.py --models simplegcn stid  # only these
    python analysis/run_analysis.py --steps export aggregate # skip the figures
    python analysis/run_analysis.py --tag mytag              # runs started with `run_experiments.py --tag mytag`

Reads  checkpoints/<model>[_<tag>]/<dataset>_<epochs>_<in>_<out>/<hash>/   (test_results/, test_metrics.json, training log)
Writes results/*.csv, results/comparison.md and results/figures/*.png      (folder from config.json -> analysis.output_dir)
Selection of windows / sensors and plot options: the `analysis` section of config.json.
"""
import argparse
from pathlib import Path

from aggregate_results import aggregate
from common import ROOT, find_runs, load_config
from export_results import export_all
from plot_results import plot_all


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--models", nargs="+", default=None, help="default: every model that has a finished run")
    p.add_argument("--dataset", default=None)
    p.add_argument("--tag", default="", help="only runs started with this --tag (default: runs without a tag)")
    p.add_argument("--ckpt-root", default=None, help="checkpoint folder (default: pems07_benchmark/checkpoints)")
    p.add_argument("--out", default=None, help="output folder (default: analysis.output_dir from config.json)")
    p.add_argument("--steps", nargs="+", choices=["export", "aggregate", "plot"], default=["export", "aggregate", "plot"])
    a = p.parse_args()

    cfg = load_config(a.config)
    out = Path(a.out) if a.out else ROOT / cfg["analysis"]["output_dir"]
    runs = find_runs(a.models, a.tag, a.dataset, a.ckpt_root)
    if not runs:
        raise SystemExit("no finished runs found (a run needs test_metrics.json); check --tag / --models / --dataset")
    print("runs:")
    for m, r in runs.items():
        print(f"  {m:10s} {r.path.relative_to(ROOT) if r.path.is_relative_to(ROOT) else r.path}")
    if "export" in a.steps:
        export_all(runs, cfg, out)
    if "aggregate" in a.steps:
        aggregate(out)
    if "plot" in a.steps:
        plot_all(runs, cfg, out)


if __name__ == "__main__":
    main()
