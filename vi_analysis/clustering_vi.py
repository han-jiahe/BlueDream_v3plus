# -*- coding: utf-8 -*-
"""
聚类 Variation of Information（论文 arXiv:2102.11182）时间序列计算。

实现论文定义的“信息变差率”（VI-dot）：
  - 总 VI       ：两个聚类之间的 Variation of Information（bit，论文公式(2)/label eq:3）
  - 球员/节点 VI：把簇对贡献均分给交集中的节点（bit，论文公式(3)/label eq:4）
  - 球队 VI     ：该队球员个人 VI 贡献之和，不含球门（bit/s）
  - VI 率       ：窗口内各样本对 VI / 时间间隔的算术平均（bit/s）

滑动窗口语义：
  每个时刻 t 对应以 t 结尾的 lag 个采样点；窗口内每一对样本都计算
  VI / 时间间隔，再对这些速率取算术平均。窗口逐样本滚动。
"""

import json
import os
from collections import defaultdict

import numpy as np

from .clustering import (
    hierarchical_clustering_by_nearest_neighbor,
    vi,
    vi_per_node,
    vi_with_per_node,
)


def _cluster_sample(sample):
    return hierarchical_clustering_by_nearest_neighbor(sample)


def _team_map_of(sample):
    """返回 {track_id: team}，以当前采样点的归属为准（含球门节点）。"""
    team_of = {}
    for p in sample["players"]:
        team_of[p["track_id"]] = p.get("team", "unknown")
    return team_of


def _moving_average(values, window):
    """尾随滑动平均；长度不足时返回空数组。"""
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.array([], dtype=float)
    csum = np.cumsum(np.insert(values, 0, 0.0))
    return (csum[window:] - csum[:-window]) / float(window)


def _pair_vi_rates(cluster_before, cluster_after, timestamp_before, timestamp_after):
    dt = float(timestamp_after) - float(timestamp_before)
    if dt <= 0:
        raise ValueError("样本时间戳必须严格递增")

    total_vi, player_contributions = vi_with_per_node(cluster_before, cluster_after)
    player_vi_rates = {
        tid: float(contrib) / dt
        for tid, contrib in player_contributions.items()
    }
    return {
        "total_vi": total_vi,
        "dt": dt,
        "vi_rate": total_vi / dt,
        "player_vi_rates": player_vi_rates,
    }


def _accumulate_pair(sums, pair, scale):
    sums["total_vi"] += scale * pair["total_vi"]
    sums["dt"] += scale * pair["dt"]
    sums["vi_rate"] += scale * pair["vi_rate"]
    for tid, rate in pair["player_vi_rates"].items():
        sums["player_vi"][tid] += scale * rate


def mean_team_vi(results):
    """Return each team's arithmetic mean VI rate across all time steps."""
    if not results:
        return {}
    teams = {"home", "away"}
    for result in results:
        teams.update(result.get("team_vi", {}).keys())
    return {
        team: sum(float(result.get("team_vi", {}).get(team, 0.0)) for result in results)
        / len(results)
        for team in sorted(teams)
    }


def _vi_rate_paper(clusters, timestamps, lag, samples):
    """论文口径（arXiv:2102.11182 §Procedures）：

    1. V̇I_t = VI(C_{t-1}, C_t) / (t_t - t_{t-1})      —— 相邻两次观测的差分率
    2. 对 V̇I 再做 4 s 滑动平均（10 Hz 下 lag=40 个采样点）

    球员/球队分解同理：先按公式(3) 得到每个节点的 VI 贡献，除以同一 Δt，
    再在同样的滑动窗口内取平均。
    """
    n = len(clusters)
    if n < 2:
        return []
    dt = []
    vi_series = []
    per_series = []
    for i in range(1, n):
        pair = _pair_vi_rates(clusters[i - 1], clusters[i],
                              timestamps[i - 1], timestamps[i])
        dt.append(pair["dt"])
        vi_series.append(pair["total_vi"])
        per_series.append(pair["player_vi_rates"])

    rates = np.asarray(vi_series, dtype=float) / np.asarray(dt, dtype=float)
    tids = sorted({tid for d in per_series for tid in d})
    per_rates = {tid: np.asarray([d.get(tid, 0.0) for d in per_series], dtype=float)
                 for tid in tids}

    mw_rate = _moving_average(rates, lag)
    mw_vi = _moving_average(vi_series, lag)
    mw_dt = _moving_average(dt, lag)
    mw_per = {tid: _moving_average(v, lag) for tid, v in per_rates.items()}

    results = []
    for k, t in enumerate(range(lag, n)):
        player_vi = {tid: float(mw_per[tid][k]) for tid in tids
                     if np.isfinite(mw_per[tid][k])}
        team_of = _team_map_of(samples[t])
        team_vi = defaultdict(float, {"home": 0.0, "away": 0.0})
        for tid, rate in player_vi.items():
            team = team_of.get(tid)
            if tid > 0 and team in ("home", "away"):
                team_vi[team] += rate
        results.append({
            "timestamp": timestamps[t],
            "frame_index": t,
            "lag": lag,
            "pair_count": lag,
            "method": "paper",
            "dt": float(mw_dt[k]),
            "total_vi": max(0.0, float(mw_vi[k])),
            "vi_rate": max(0.0, float(mw_rate[k])),
            "player_vi": player_vi,
            "team_vi": dict(team_vi),
        })
    return results


def compute_vi_rates(samples, lag=40, method="paper"):
    """
    计算逐时刻（滚动窗口）的 VI 率序列。

    method="paper"（默认，论文口径）：
        V̇I_t = VI(C_{t-1}, C_t) / Δt，再做 lag 个采样点的滑动平均。
        论文原文："the usage of differentials and measuring change in bps";
        "Results shown use 4s sample windows"（10 Hz → lag=40）。

    method="pairs"（旧实现，保留用于对比）：
        以 t 结尾的 lag 个采样点内，所有两两样本对的 VI/Δt 取算术平均。
        注意：**这不是论文的定义**——它把 0.1 s~4 s 不同间隔的对混在一起平均，
        会把论文强调的"约 80% 采样点聚类不变"的稀疏性和尖峰结构抹平。

    Args:
        samples: samples.json 读入的 list；每个元素含 timestamp / players / ...
        lag: 滑动平均窗口（采样点数），10 Hz 下 40 点 = 4 s。
        method: "paper" 或 "pairs"。

    Returns:
        list[dict]，键：timestamp / frame_index / lag / dt / total_vi /
        vi_rate / player_vi / team_vi / method
    """
    if lag < 2:
        raise ValueError("lag 必须 >= 2（窗口至少需要两个样本）")
    if len(samples) < lag + 1:
        return []

    timestamps = [float(sample["timestamp"]) for sample in samples]
    if any(not np.isfinite(timestamp) for timestamp in timestamps):
        raise ValueError("样本时间戳必须是有限数值")
    if any(after <= before for before, after in zip(timestamps, timestamps[1:])):
        raise ValueError("样本时间戳必须严格递增")

    clusters = [_cluster_sample(s) for s in samples]
    if method == "paper":
        return _vi_rate_paper(clusters, timestamps, lag, samples)
    if method != "pairs":
        raise ValueError(f"未知 method: {method!r}")

    results = []
    pair_count = lag * (lag - 1) // 2
    pair_records = defaultdict(list)
    sums = {
        "total_vi": 0.0,
        "dt": 0.0,
        "vi_rate": 0.0,
        "player_vi": defaultdict(float),
    }

    for t in range(len(samples)):
        if t < lag - 1:
            continue

        if t == lag - 1:
            for i in range(t - lag + 1, t + 1):
                for j in range(i + 1, t + 1):
                    pair = _pair_vi_rates(
                        clusters[i], clusters[j], timestamps[i], timestamps[j]
                    )
                    pair_records[i].append((j, pair))
                    _accumulate_pair(sums, pair, 1.0)
        else:
            oldest = t - lag
            for _, pair in pair_records.pop(oldest, []):
                _accumulate_pair(sums, pair, -1.0)

            for i in range(oldest + 1, t):
                pair = _pair_vi_rates(
                    clusters[i], clusters[t], timestamps[i], timestamps[t]
                )
                pair_records[i].append((t, pair))
                _accumulate_pair(sums, pair, 1.0)

        player_vi_rate = {
            tid: max(0.0, rate / pair_count)
            for tid, rate in sums["player_vi"].items()
        }
        team_of = _team_map_of(samples[t])
        team_vi = defaultdict(float, {"home": 0.0, "away": 0.0})
        for tid, rate in player_vi_rate.items():
            team = team_of.get(tid)
            if tid > 0 and team in ("home", "away"):
                team_vi[team] += rate

        results.append({
            "timestamp": timestamps[t],
            "frame_index": t,
            "lag": lag,
            "pair_count": pair_count,
            "dt": sums["dt"] / pair_count,
            "total_vi": max(0.0, sums["total_vi"] / pair_count),
            "vi_rate": max(0.0, sums["vi_rate"] / pair_count),
            "player_vi": player_vi_rate,
            "team_vi": dict(team_vi),
        })

    return results


def compute_vi_rates_to_json(samples, output_json_path, lag=40):
    """计算 VI 率序列并保存为 JSON（附带自检）。"""
    results = compute_vi_rates(samples, lag=lag)
    for r in results:
        s_player = sum(r["player_vi"].values())
        assert abs(s_player - r["vi_rate"]) < 1e-6, (
            f"自检失败：sum(player_vi)={s_player} != vi_rate={r['vi_rate']}")
    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"VI 率序列已保存至 {output_json_path}（{len(results)} 个时刻）")
    return results


# ============================================================
# 自检（验证公式(2)/(3) 与滚动窗口语义）
# ============================================================

def _mk_node(tid, team, x, y):
    return {"track_id": tid, "team": team, "field": {"x": x, "y": y}}


def _selfcheck():
    import math

    # ---- 1) 相同聚类 → VI = 0，每个节点贡献 0 ----
    A = {0: [_mk_node(1, "home", 0, 0), _mk_node(2, "away", 10, 0)]}
    B = {0: [_mk_node(1, "home", 0, 0), _mk_node(2, "away", 10, 0)]}
    assert abs(vi(A, B)) < 1e-12, "相同聚类应 VI=0"
    assert all(abs(v) < 1e-12 for v in vi_per_node(A, B).values())

    # ---- 2) 一个 4 节点簇裂成两个 2 节点簇 → VI = 1 bit，每节点 0.25 bit ----
    A = {0: [_mk_node(i, "home" if i % 2 else "away", i, 0) for i in range(1, 5)]}
    B = {0: [_mk_node(1, "home", 1, 0), _mk_node(2, "away", 2, 0)],
         1: [_mk_node(3, "home", 3, 0), _mk_node(4, "away", 4, 0)]}
    total = vi(A, B)
    assert abs(total - 1.0) < 1e-9, f"4 裂成 2+2 应 VI=1，实际 {total}"
    contrib = vi_per_node(A, B)
    assert all(abs(v - 0.25) < 1e-9 for v in contrib.values()), contrib

    # ---- 2b) 节点消失（换人/漏检）→ 单元素簇补入，VI > 0，不丢概率质量 ----
    A = {0: [_mk_node(1, "home", 1, 0), _mk_node(2, "home", 2, 0),
             _mk_node(3, "home", 3, 0)]}
    B = {0: [_mk_node(1, "home", 1, 0), _mk_node(2, "home", 2, 0)]}
    total = vi(A, B)
    expected = -((2.0 / 3.0) * math.log2(2.0 / 3.0)
                 + (1.0 / 3.0) * math.log2(1.0 / 3.0))
    assert abs(total - expected) < 1e-9, f"节点消失应 VI={expected}，实际 {total}"
    per = vi_per_node(A, B)
    assert set(per.keys()) == {1, 2, 3}, "消失节点也应有贡献"
    assert abs(sum(per.values()) - total) < 1e-9
    assert all(v >= 0 for v in per.values()), "节点贡献应非负"

    # ---- 3) 每节点贡献之和 == 总 VI（随机打乱也不破坏恒等式） ----
    for _ in range(50):
        ids = list(range(1, 7))
        rng = np.random.default_rng(12345 + _)
        a_assign = {tid: int(rng.integers(0, 3)) for tid in ids}
        b_assign = {tid: int(rng.integers(0, 3)) for tid in ids}
        A = {}
        B = {}
        for tid in ids:
            A.setdefault(a_assign[tid], []).append(_mk_node(tid, "home", tid, 0))
            B.setdefault(b_assign[tid], []).append(_mk_node(tid, "home", tid, 0))
        tot = vi(A, B)
        per = vi_per_node(A, B)
        assert abs(sum(per.values()) - tot) < 1e-9, (tot, per)

    # ---- 4) 论文口径：相邻样本差分率，再做 lag 点滑动平均 ----
    import sys
    import unittest.mock

    a = {0: [_mk_node(1, "home", 0, 0), _mk_node(2, "home", 1, 0),
             _mk_node(-1, "home", 2, 0)],
         1: [_mk_node(3, "away", 3, 0), _mk_node(4, "away", 4, 0),
             _mk_node(-2, "away", 5, 0)]}
    b = {0: [_mk_node(1, "home", 0, 0), _mk_node(3, "away", 1, 0),
             _mk_node(-2, "away", 2, 0)],
         1: [_mk_node(2, "home", 3, 0), _mk_node(4, "away", 4, 0),
             _mk_node(-1, "home", 5, 0)]}
    samples = [
        {"timestamp": 0.0, "players": [p for cluster in a.values() for p in cluster],
         "_clusters": a},
        {"timestamp": 1.0, "players": [p for cluster in b.values() for p in cluster],
         "_clusters": b},
        {"timestamp": 3.0, "players": [p for cluster in a.values() for p in cluster],
         "_clusters": a},
        {"timestamp": 4.0, "players": [p for cluster in b.values() for p in cluster],
         "_clusters": b},
    ]
    with unittest.mock.patch.object(
        sys.modules[__name__],
        "_cluster_sample",
        side_effect=lambda sample: sample["_clusters"],
    ):
        rates = compute_vi_rates(samples, lag=3)
        rates_pairs = compute_vi_rates(samples, lag=3, method="pairs")
    v_ab = vi(a, b)
    # 相邻差分率：V/1, V/2, V/1 → 滑动平均 = (V + 0.5V + V)/3
    expected_rate = v_ab * (1.0 + 0.5 + 1.0) / 3.0
    assert len(rates) == 1, rates
    r = rates[0]
    assert r["method"] == "paper"
    assert abs(r["vi_rate"] - expected_rate) < 1e-9, (r["vi_rate"], expected_rate)
    assert abs(r["dt"] - (1.0 + 2.0 + 1.0) / 3.0) < 1e-9
    assert abs(sum(r["player_vi"].values()) - r["vi_rate"]) < 1e-9
    assert abs(
        sum(r["team_vi"].values())
        - sum(v for tid, v in r["player_vi"].items() if tid > 0)
    ) < 1e-9
    assert abs(sum(r["team_vi"].values()) - r["vi_rate"]) > 1e-6
    # 两种口径必须给出不同的数字（旧实现把所有样本对混在一起平均）
    old = rates_pairs[0]["vi_rate"]
    assert abs(old - expected_rate) > 1e-6, (old, expected_rate)
    assert abs(old - v_ab * (1.0 + 0.5) / 3.0) < 1e-9
    average_teams = mean_team_vi(rates)
    assert abs(average_teams["home"] - sum(r["team_vi"]["home"] for r in rates) / 1) < 1e-9

    steady_sample = {
        "players": [_mk_node(1, "home", 0, 0), _mk_node(2, "away", 10, 0)]
    }
    forty_samples = [
        {"timestamp": t * 0.1, **steady_sample}
        for t in range(40)
    ]
    assert compute_vi_rates(forty_samples[:39], lag=40) == []
    # 40 个采样点只有 39 个相邻差分率，凑不满 40 点窗口 → 无输出（需要 lag+1 个采样点）
    assert compute_vi_rates(forty_samples, lag=40) == []
    forty_one = forty_samples + [{"timestamp": 40 * 0.1, **steady_sample}]
    forty_rates = compute_vi_rates(forty_one, lag=40)
    assert len(forty_rates) == 1
    assert abs(forty_rates[0]["vi_rate"]) < 1e-12
    assert abs(forty_rates[0]["vi_rate"]) < 1e-12

    print("clustering_vi self-check passed (all assertions OK)")


if __name__ == "__main__":
    # 本模块使用包内相对导入，请以 `python -m vi_analysis.clustering_vi` 运行自检
    _selfcheck()
