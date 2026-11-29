"""Stage 4: train + evaluate one experiment from one config file.

Replaces legacy 06a/06b/06c/06d (four near-identical copies): the differences
between "baseline", "ablation" and "production" are now just config files.

Example:
    python pipeline/04_train.py --config configs/v2_template.yaml
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.experiment import run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    res = run_experiment(args.config)
    for f in res["folds"]:
        if "skipped" in f:
            print(f"fold {f['fold']}: skipped ({f['skipped']})")
            continue
        m, b = f["model"], f["base_rate"]
        print(f"fold {f['fold']}: PR-AUC model {m['pr_auc']:.3f} vs base rate {b['pr_auc']:.3f}"
              + (f" | event recall {f['events']['event_recall']:.2f}" if "events" in f else ""))
    print(json.dumps({"results": res["name"]}))


if __name__ == "__main__":
    main()
