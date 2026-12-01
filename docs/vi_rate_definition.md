# VI 速率（V̇I）口径说明与修正

本目录的实现依据 **arXiv:2102.11182v4**, *The Soccer Game, bit by bit: An
information-theoretic analysis*（Pereira 等）。本文档说明论文口径、
原实现的偏差，以及修正后的代码位置，便于复核。

## 1. 论文定义

每个采样点是一次「聚类」（节点 = 22 名球员 + 2 个球门，按最近邻聚成 simplex）。
论文 Methods 与 Appendix 明确：

> “the usage of **differentials** and measuring change in **bps**, denoted as V̇I”
> “To illustrate how V̇I is computed … the transition … from moment t to t+0.9s …
> The end result is VI = 0.785615 or, given that we are measuring a **0.9 s interval**,
> **V̇I = 0.785615 / 0.9 = 0.872905 bps**.”

即：

1. **一个 V̇I 点 = 一对相邻观测的 VI 除以它们的时间差**（10 Hz 下恒为 0.1 s；
   丢帧时用实际间隔）；
2. **4 s 滑动平均**只是对这条 V̇I 序列做平滑（10 Hz → 40 个点），
   **不改变分母，也不涉及窗口内多对平均**。

VI 本身由列联表计算（论文 Eq.3），球员分解由 Eq.4 给出（把格子贡献均分给交集节点）。

## 2. 原实现的偏差

`compute_vi_rates()` 原来在「以 t 结尾的 40 个采样点」窗口内，对所有
**780 个样本对**计算 `VI(i,j)/|t_j−t_i|` 再取算术平均。这不是论文口径：

* 分母随样本对变化（0.1–3.9 s），而不是固定的 0.1 s；
* VI 随间隔呈对数式增长，`VI/Δt` 随 Δt 单调下降（0.1 s ≈ 0.45 bps →
  3.9 s ≈ 0.25 bps），把长间隔混进来会把均值压低；
* 780 对高度重叠，等同一记强低通滤波，尖峰被抹平。

实测（SkillCorner 澳超 10 场，全场）：

| 指标 | 原实现 | 论文口径 | 论文原文 |
|---|---|---|---|
| 均值 | 0.435 bps | **0.557 bps** | 0.597 |
| 未平滑标准差 | 0.190 | **1.416** | 1.30 |
| 零变化比例 | — | **81.6 %** | ~80 % |

零变化比例与标准差是最强的判别指标：论文「几乎 80 % 的观测聚类不变」这一结构
只存在于相邻样本之间。

## 3. 修正后的代码位置

| 内容 | 位置 |
|---|---|
| 相邻两帧 → VI | `vi_analysis/clustering.py` `_contingency()` / `vi()` |
| VI 公式 Eq.3、球员分解 Eq.4 | `vi_analysis/clustering.py` `vi_with_per_node()` |
| 速率 V̇I = VI/Δt | `vi_analysis/clustering_vi.py` `_vi_rate_paper()` |
| 4 s 尾随滑动平均 | `vi_analysis/clustering_vi.py` `_moving_average()` |
| 对外入口（含 `method` 参数） | `vi_analysis/clustering_vi.py` `compute_vi_rates()` |

`compute_vi_rates(samples, lag=40, method="paper")` 默认即论文口径；
`method="pairs"` 保留旧实现用于对比与回归测试。

## 4. 自检与验证

```bash
python -m vi_analysis.clustering_vi                 # 单元自检（含新旧口径必须不同）
python scripts/validate_vi_paper_definition.py      # 两种口径对比（合成数据）
python scripts/validate_vi_paper_definition.py --samples work/<match>_samples.json
```

## 5. 数据接口

SkillCorner 追踪数据 → 本项目 CSV（`帧号,球员ID,真实X(米),真实Y(米),队伍`）：

```bash
python -m data_tools.sc_jsonl_to_csv \
    --tracking <id>_tracking_extrapolated.jsonl \
    --match    <id>_match.json \
    --out      work/<id>.csv
```

坐标系：SkillCorner 以球场中心为原点、单位米；本脚本转成 105×68、左上原点，
再由 `data_tools/csv2json.build_samples()` 翻回左下原点，与项目内部约定一致。
球门节点（track_id −1 / −2）由 `build_samples()` 补入，符合论文的 24 节点设定。
