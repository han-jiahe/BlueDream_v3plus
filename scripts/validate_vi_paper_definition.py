#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the VI-rate definition against the paper (arXiv:2102.11182 v4).

The paper defines (Methods + Appendix):

    V̇I_t = VI(C_{t-1}, C_t) / (t_t - t_{t-1})        # one pair, its own Δt
    V̇I is then shown on a 4 s moving-average window    # smoothing only

The previous implementation averaged VI(i,j)/|t_j-t_i| over **all pairs** inside
the trailing 40-sample window (780 pairs), which is a different estimator: it
mixes 0.1–3.9 s separations, biases the mean down and flattens the spikes.

This script prints the two definitions on
  (a) a small synthetic example, and
  (b) optionally a real samples.json produced by data_tools/csv2json.py

Usage:
    python scripts/validate_vi_paper_definition.py
    python scripts/validate_vi_paper_definition.py --samples work/<match>_samples.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from vi_analysis.clustering_vi import _cluster_sample, compute_vi_rates  # noqa: E402

LAG = 40          # 40 samples @ 10 Hz = 4 s


def _node(tid, x, y=None):
    return {"track_id": tid, "team": "home",
            "field": {"x": float(x), "y": float(y if y is not None else 34.0)}}


def synthetic_samples(n=120, seed=0):
    """A toy match: 24 nodes walking, occasionally regrouping."""
    rng = np.random.default_rng(seed)
    samples = []
    pos = rng.normal(0, 8, size=(24, 2))
    for t in range(n):
        pos = pos + rng.normal(0, 0.35, size=(24, 2))
        if t % 17 == 0:                      # regroup now and then -> spikes
            pos[12:] = pos[:12] + rng.normal(0, 3, size=(12, 2))
        players = [_node(i + 1, 52.5 + pos[i, 0], 34.0 + pos[i, 1]) for i in range(22)]
        players.append(_node(-1, 0.0, 34.0))
        players.append(_node(-2, 105.0, 34.0))
        samples.append({"timestamp": t / 10.0, "players": players})
    return samples


def report(name, samples):
    paper = compute_vi_rates(samples, lag=LAG, method="paper")
    pairs = compute_vi_rates(samples, lag=LAG, method="pairs")
    if not paper:
        print(f"  {name}: 样本太少（需要 > {LAG} 个），跳过")
        return
    p = np.array([r["vi_rate"] for r in paper])
    q = np.array([r["vi_rate"] for r in pairs]) if pairs else np.array([])
    # 未平滑的相邻差分率
    clusters = [_cluster_sample(s) for s in samples]
    ts = [s["timestamp"] for s in samples]
    raw = []
    from vi_analysis.clustering import vi
    for a, b, ta, tb in zip(clusters, clusters[1:], ts, ts[1:]):
        raw.append(vi(a, b) / (tb - ta))
    raw = np.array(raw)
    print(f"  {name}")
    print(f"    原始相邻差分  均值 {raw.mean():.4f}  标准差 {raw.std():.4f}  "
          f"零值比例 {(np.abs(raw) < 1e-12).mean()*100:.1f}%")
    print(f"    论文口径(4s)  均值 {p.mean():.4f}  标准差 {p.std():.4f}")
    if q.size:
        print(f"    旧口径(780对) 均值 {q.mean():.4f}  标准差 {q.std():.4f}")
        print(f"    → 均值差 {(q.mean()-p.mean())/p.mean()*100:+.1f}%，"
              f"标准差比 {q.std()/p.std():.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=None, help="real samples.json (optional)")
    args = ap.parse_args()

    print("=== 合成数据（验证两种口径确实不同）===")
    report("synthetic", synthetic_samples())

    if args.samples:
        print(f"\n=== 真实数据：{args.samples} ===")
        data = json.loads(Path(args.samples).read_text(encoding="utf-8"))
        report(Path(args.samples).stem, data)

    print("\n自检（论文口径的单元测试）：python -m vi_analysis.clustering_vi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
