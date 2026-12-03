"""Stage 4: train + evaluate one experiment from one config file.

Replaces legacy 06a/06b/06c/06d (four near-identical copies): the differences
between "baseline", "ablation" and "production" are now just config files.
With ``model: {name: none}`` only the baselines are scored (Step 6b).

Example:
    python pipeline/04_train.py --config configs/v2_baselines.yaml
    python pipeline/04b_summarise.py --name v2_baselines
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.experiment import run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    t0 = time.time()
    res = run_experiment(args.config)
    for f in res["folds"]:
        if "skipped" in f:
            print(f"fold {f['fold']}: skipped ({f['skipped']})", flush=True)
            continue
        parts = [f"{k} {v['all']['pr_auc']:.3f}" for k, v in f["scores"].items()]
        print(f"fold {f['fold']} ({f['test_start'][:7]}): PR-AUC " + " | ".join(parts), flush=True)
        for k, v in f.get("errors", {}).items():
            print(f"   ! {k} failed: {v}", flush=True)
    print(json.dumps({"results": res["name"], "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
