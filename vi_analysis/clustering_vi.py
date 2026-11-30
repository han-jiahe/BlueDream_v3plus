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


def compute_vi_rates(samples, lag=40):
    """
    计算逐时刻（滚动窗口）的 VI 率序列。

    Args:
        samples: samples.json 读入的 list；每个元素含 timestamp / players / ...
        lag: 窗口长度（采样点数）。每个窗口的所有无序样本对均参与平均。

    Returns:
        list[dict]，每个元素对应一个时刻 t（窗口末端），键：
          - timestamp : 该时刻（秒）
          - frame_index: 采样点下标 t
          - lag       : 窗口长度（采样点数）
          - total_vi  : 窗口内样本对的平均总 VI（bit）
          - dt        : 窗口内样本对的平均时间间隔（秒）
          - vi_rate   : 窗口内所有样本对 VI / dt 的算术平均（bit/s）
          - player_vi : {track_id: VI 率}（公式(3)，含球员和球门）
          - team_vi   : {team: VI 率}（仅累加该队球员，不含球门）

    节点数 n 取每个样本对两个聚类的节点并集；单侧缺失的节点按单元素簇补入。

    全场 VI 和球员/球门 VI 使用论文公式(2)/(3)。球队 VI 按说明文件，
    只对正数球员 track_id 的个人贡献求和，不包含球门节点。
    """
    if lag < 2:
        raise ValueError("lag 必须 >= 2（窗口至少需要两个样本）")
    if len(samples) < lag:
        return []

    timestamps = [float(sample["timestamp"]) for sample in samples]
    if any(not np.isfinite(timestamp) for timestamp in timestamps):
        raise ValueError("样本时间戳必须是有限数值")
    if any(after <= before for before, after in zip(timestamps, timestamps[1:])):
        raise ValueError("样本时间戳必须严格递增")

    clusters = [_cluster_sample(s) for s in samples]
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

    # ---- 4) Every pair in a 3-sample window contributes its own VI / dt rate ----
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
    assert len(rates) == 2
    expected_rate = vi(a, b) * (1.0 + 0.5) / 3.0
    for r in rates:
        assert r["pair_count"] == 3
        assert abs(r["vi_rate"] - expected_rate) < 1e-9
        assert abs(r["dt"] - 2.0) < 1e-9
        assert abs(sum(r["player_vi"].values()) - r["vi_rate"]) < 1e-9
        assert abs(
            sum(r["team_vi"].values())
            - sum(v for tid, v in r["player_vi"].items() if tid > 0)
        ) < 1e-9
        assert abs(sum(r["team_vi"].values()) - r["vi_rate"]) > 1e-6
    average_teams = mean_team_vi(rates)
    assert abs(average_teams["home"] - sum(r["team_vi"]["home"] for r in rates) / 2) < 1e-9

    steady_sample = {
        "players": [_mk_node(1, "home", 0, 0), _mk_node(2, "away", 10, 0)]
    }
    forty_samples = [
        {"timestamp": t * 0.1, **steady_sample}
        for t in range(40)
    ]
    assert compute_vi_rates(forty_samples[:39], lag=40) == []
    forty_rates = compute_vi_rates(forty_samples, lag=40)
    assert len(forty_rates) == 1
    assert forty_rates[0]["pair_count"] == 780
    assert abs(forty_rates[0]["vi_rate"]) < 1e-12

    print("clustering_vi self-check passed (all assertions OK)")


if __name__ == "__main__":
    # 本模块使用包内相对导入，请以 `python -m vi_analysis.clustering_vi` 运行自检
    _selfcheck()
