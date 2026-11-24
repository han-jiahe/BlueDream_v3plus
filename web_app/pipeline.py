"""
BlueDream v3plus — Local Analysis Pipeline
Wraps VI computation + chart generation for the web interface.

Consumes CSV output from detector/ module.
Format: 帧号,球员ID,画面X,画面Y,雷达X,雷达Y,真实X(米),真实Y(米),队伍
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# ── Ensure v3plus modules are importable ──────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUT_DIR, PITCH_LENGTH, PITCH_WIDTH


# ── CSV → samples.json ────────────────────────────────

def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    """Read a detection CSV with encoding fallback (utf-8-sig → utf-8 → gbk)."""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            with open(csv_path, "r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Cannot decode CSV: {csv_path}")


def csv_to_samples(csv_path: Path, output_path: Optional[Path] = None, fps: float = 10.0) -> Path:
    """Convert detection CSV to samples.json format (standard input rate: 10Hz)."""
    from data_tools.csv2json import build_samples

    if output_path is None:
        output_path = csv_path.parent / "samples.json"

    rows = _read_csv_rows(csv_path)

    field_corners = [
        [192, 108], [1728, 108], [1728, 972], [192, 972],
    ]

    samples = build_samples(rows=rows, fps=fps, field_corners=field_corners)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    return output_path


# ── VI Distribution (Clustering VI) ───────────────────

def compute_vi_distribution(
    samples_json: Path,
    output_path: Optional[Path] = None,
    window_size: int = 40,  # 4 seconds @ 10Hz standard
) -> Path:
    """Compute the paper's clustering VI rate over a rolling window (per-timestep)."""
    from vi_analysis import compute_vi_distribution as _compute

    if output_path is None:
        output_path = samples_json.parent / "VI_distribution.json"

    _compute(
        samples_json_path=str(samples_json),
        output_json_path=str(output_path),
        window_size=window_size,
    )
    return output_path


# ── Voronoi VI ────────────────────────────────────────

def compute_voronoi_vi(csv_path: Path, output_path: Optional[Path] = None) -> Path:
    """【附加项】Compute spatial Voronoi influence VI from detection CSV (NOT the paper's VI)."""
    from vi_analysis.voronoi_vi import compute_voronoi_vi_from_csv

    if output_path is None:
        output_path = csv_path.parent / "voronoi_vi.json"

    compute_voronoi_vi_from_csv(
        csv_path=str(csv_path),
        output_json_path=str(output_path),
        include_referee=False,
    )
    return output_path


# ── Team Map ──────────────────────────────────────────

def _load_team_map(csv_path: Path) -> Dict[int, str]:
    """Load player_id → team (home/away) mapping from CSV."""
    team_map = {}
    for row in _read_csv_rows(csv_path):
        pid = int(row.get("球员ID", -1))
        team_val = int(row.get("队伍", -1))
        if pid > 0 and team_val in (0, 1):
            team_map[pid] = "home" if team_val == 0 else "away"
    return team_map


# ── Chart Generators ──────────────────────────────────

def generate_vi_chart(vi_json: Path, output_path: Optional[Path] = None) -> Path:
    """VI distribution time-series chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(vi_json, "r", encoding="utf-8") as f:
        vi_data = json.load(f)

    times = [d["timestamp"] for d in vi_data]
    vi_vals = [d["vi_rate"] for d in vi_data]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, vi_vals, color="#FF1493", linewidth=2)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("VI rate (bits/s)")
    ax.set_title("Information Variation Rate (VI-dot) Over Time")
    ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = vi_json.parent / "vi_distribution_chart.png"
    plt.savefig(str(output_path), dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_heatmap(
    csv_path: Path,
    player_id: int,
    output_path: Optional[Path] = None,
) -> Path:
    """Player heatmap on 105×68m pitch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row.get("球员ID", -1)) == player_id:
                x = float(row.get("真实X(米)", 0))
                y = 68.0 - float(row.get("真实Y(米)", 0))  # flip to bottom-left origin
                positions.append((x, y))

    if not positions:
        positions = [(0, 0)]

    xs, ys = zip(*positions)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    h = ax.hist2d(xs, ys, bins=(105, 68), range=[[0, 105], [0, 68]], cmap="hot", cmin=1)
    plt.colorbar(h[3], ax=ax, label="Frame Count")
    ax.set_xlim(0, PITCH_LENGTH)
    ax.set_ylim(0, PITCH_WIDTH)
    ax.set_title(f"Player {player_id} Heatmap")
    ax.set_aspect("equal")

    if output_path is None:
        output_path = csv_path.parent / f"heatmap_p{player_id}.png"
    plt.savefig(str(output_path), dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_vi_density(vi_json: Path, output_path: Optional[Path] = None) -> Path:
    """VI probability density chart (histogram + KDE)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    with open(vi_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    vi_values = np.array([d["vi_rate"] for d in data])
    vi_values = vi_values[vi_values >= 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vi_values, bins=20, density=True, alpha=0.6, color="steelblue",
            edgecolor="black", label="Histogram")
    try:
        kde = gaussian_kde(vi_values, bw_method="scott")
        xr = np.linspace(vi_values.min(), vi_values.max(), 200)
        ax.plot(xr, kde(xr), "r-", lw=2, label="KDE")
    except Exception:
        pass
    ax.axvline(np.mean(vi_values), color="green", ls="--",
               label=f"Mean: {np.mean(vi_values):.3f}")
    ax.axvline(np.median(vi_values), color="orange", ls="--",
               label=f"Median: {np.median(vi_values):.3f}")
    ax.set_xlabel("VI rate (bits/s)"); ax.set_ylabel("Density")
    ax.set_title("VI Probability Density Distribution")
    ax.legend(); ax.grid(alpha=0.6)
    plt.tight_layout()

    if output_path is None:
        output_path = vi_json.parent / "vi_distribution_density.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── Paper Clustering VI Charts (player / team) ────────

def generate_player_vi_ranking(vi_json: Path, csv_path: Path,
                               output_path: Optional[Path] = None) -> Optional[Path]:
    """Player ranking by paper clustering VI (mean per-player VI rate, bits/s).

    Reads the clustering VI JSON (list of per-timestep dicts) — NOT the Voronoi
    influence JSON. Excludes the two goal nodes (track_id -1/-2).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(vi_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    team_map = _load_team_map(csv_path)

    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for d in data:
        for pid, rate in d.get("player_vi", {}).items():
            if pid in ("-1", "-2"):
                continue  # goal nodes
            sums[pid] = sums.get(pid, 0.0) + float(rate)
            counts[pid] = counts.get(pid, 0) + 1

    if not sums:
        return None

    avg = {pid: sums[pid] / counts[pid] for pid in sums}
    ranked = sorted(avg.items(), key=lambda kv: -kv[1])[:15]

    labels, values, colors = [], [], []
    for pid, v in ranked:
        team = team_map.get(int(pid), "?")
        labels.append(f"P{pid} ({team})")
        values.append(v)
        colors.append("#1E90FF" if team == "home" else "#FF6347" if team == "away" else "#9E9E9E")

    labels.reverse(); values.reverse(); colors.reverse()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(labels, values, color=colors)
    ax.set_xlabel("Mean VI rate (bits/s)")
    ax.set_title("Player Ranking by Paper Clustering VI (Top 15)")
    ax.grid(True, axis="x", alpha=0.3)

    if output_path is None:
        output_path = vi_json.parent / "player_vi_ranking.png"
    plt.savefig(str(output_path), dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_team_vi_chart(vi_json: Path, output_path: Optional[Path] = None) -> Path:
    """Team VI rate (paper clustering VI) over time: home vs away."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(vi_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    times = [d["timestamp"] for d in data]
    home = [float(d.get("team_vi", {}).get("home", 0.0)) for d in data]
    away = [float(d.get("team_vi", {}).get("away", 0.0)) for d in data]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, home, color="#1E90FF", lw=1.5, label="Home team")
    ax.plot(times, away, color="#FF6347", lw=1.5, label="Away team")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Team VI rate (bits/s)")
    ax.set_title("Team VI Rate (Paper Clustering VI)")
    ax.legend(); ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = vi_json.parent / "team_vi_chart.png"
    plt.savefig(str(output_path), dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_player_vi_timeseries(vi_json: Path, csv_path: Path, player_id: int,
                                  output_path: Optional[Path] = None) -> Path:
    """Single player paper VI rate over time, overlaid with home/away team VI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(vi_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    team_map = _load_team_map(csv_path)
    pid_key = str(player_id)

    times = [d["timestamp"] for d in data]
    pvals = [float(d.get("player_vi", {}).get(pid_key, 0.0)) for d in data]
    home = [float(d.get("team_vi", {}).get("home", 0.0)) for d in data]
    away = [float(d.get("team_vi", {}).get("away", 0.0)) for d in data]

    if all(v == 0.0 for v in pvals):
        raise ValueError(f"Player {player_id} not found in clustering VI data")

    team = team_map.get(player_id, "?")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(times, pvals, color="#FF1493", lw=1.5, alpha=0.9,
            label=f"P{player_id} ({team}) VI rate")
    ax.plot(times, home, color="#1E90FF", lw=1.2, alpha=0.6, linestyle="--",
            label="Home team VI rate")
    ax.plot(times, away, color="#FF6347", lw=1.2, alpha=0.6, linestyle="--",
            label="Away team VI rate")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("VI rate (bits/s)")
    ax.set_title(f"Player {player_id} vs Team VI Rate (Paper Clustering VI)")
    ax.legend(); ax.grid(True, alpha=0.3)

    if output_path is None:
        output_path = vi_json.parent / f"player_{player_id}_vi_timeseries.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── Trajectory Visualization ──────────────────────────
_PLAYER_COLORS = ["#FF1493", "#00BFFF", "#FF6347", "#FFD700", "#7B68EE",
                  "#00FA9A", "#FF8C00", "#1E90FF", "#DC143C", "#32CD32"]
_BALL_COLOR = "#FF0000"


def _draw_pitch(ax):
    """Draw 105×68m FIFA pitch on matplotlib axes."""
    import matplotlib.patches as patches
    ax.plot([0, 105, 105, 0, 0], [0, 0, 68, 68, 0], c="black", lw=2)
    ax.plot([52.5, 52.5], [0, 68], c="black", lw=1.5)
    ax.add_patch(patches.Arc((52.5, 34), 18.3, 18.3, angle=0, theta1=0, theta2=360,
                             edgecolor="black", lw=1.5, fill=False))
    ax.plot([0, 16.5, 16.5, 0], [13.84, 13.84, 54.16, 54.16], c="black", lw=1.5)
    ax.plot([105, 88.5, 88.5, 105], [13.84, 13.84, 54.16, 54.16], c="black", lw=1.5)
    ax.plot([0, 5.5, 5.5, 0], [24.84, 24.84, 43.16, 43.16], c="black", lw=1.5)
    ax.plot([105, 99.5, 99.5, 105], [24.84, 24.84, 43.16, 43.16], c="black", lw=1.5)
    for gx, gy in [(0, 30.34), (105, 30.34)]:
        ax.add_patch(patches.Rectangle((gx - 0.5, gy - 2.67), 0.5, 5.34, fc="black", lw=1))
    ax.set_xlim(-2, 107); ax.set_ylim(-2, 70)
    ax.set_aspect("equal"); ax.axis("off")


def generate_multi_player_trajectory(
    csv_path: Path,
    player_ids: List[int],
    task_id: str,
    include_ball: bool = False,
    output_path: Optional[Path] = None,
) -> Path:
    """Multi-player trajectory on standard pitch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    player_positions: Dict[int, List[tuple]] = {pid: [] for pid in player_ids}
    ball_positions: List[tuple] = []

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = int(row.get("球员ID", -1))
            rx = float(row.get("真实X(米)", 0))
            ry = 68.0 - float(row.get("真实Y(米)", 0))  # flip to bottom-left origin
            if pid in player_positions:
                player_positions[pid].append((rx, ry))
            if include_ball and pid == -3:
                ball_positions.append((rx, ry))

    fig, ax = plt.subplots(figsize=(12, 7.8))
    _draw_pitch(ax)

    for i, pid in enumerate(player_ids):
        pts = player_positions.get(pid, [])
        if pts:
            xs, ys = zip(*pts)
            color = _PLAYER_COLORS[i % len(_PLAYER_COLORS)]
            ax.plot(xs, ys, color=color, lw=1.5, alpha=0.7, label=f"P{pid}")
            ax.scatter(xs[0], ys[0], color=color, s=60, marker="o",
                       edgecolors="white", lw=0.5, zorder=5)
            ax.scatter(xs[-1], ys[-1], color=color, s=80, marker="s",
                       edgecolors="white", lw=0.5, zorder=5)
    ax.scatter([], [], color="gray", s=60, marker="o", edgecolors="white", lw=0.5, label="Start")
    ax.scatter([], [], color="gray", s=80, marker="s", edgecolors="white", lw=0.5, label="End")

    if include_ball and ball_positions:
        bxs, bys = zip(*ball_positions)
        ax.plot(bxs, bys, color=_BALL_COLOR, lw=2.5, alpha=0.6, linestyle="--", label="Ball")
        ax.scatter(bxs[0], bys[0], color=_BALL_COLOR, s=70, marker="D",
                   edgecolors="white", lw=0.5, zorder=5)

    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title(f"Player Trajectories{' + Ball' if include_ball else ''}", fontsize=12)
    plt.tight_layout()

    if output_path is None:
        output_path = csv_path.parent / "player_trajectories.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_ball_trajectory(
    csv_path: Path,
    task_id: str,
    output_path: Optional[Path] = None,
) -> Optional[Path]:
    """Ball trajectory on standard pitch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = int(row.get("球员ID", -1))
            if pid == -3:
                rx = float(row.get("真实X(米)", 0))
                ry = 68.0 - float(row.get("真实Y(米)", 0))  # flip to bottom-left origin
                positions.append((rx, ry))

    if not positions:
        return None

    fig, ax = plt.subplots(figsize=(12, 7.8))
    _draw_pitch(ax)
    xs, ys = zip(*positions)
    ax.plot(xs, ys, color=_BALL_COLOR, lw=2.5, alpha=0.6, label="Ball")
    ax.scatter(xs[0], ys[0], color="green", s=80, marker="D",
               edgecolors="white", lw=0.5, zorder=5, label="Start")
    ax.scatter(xs[-1], ys[-1], color="red", s=80, marker="s",
               edgecolors="white", lw=0.5, zorder=5, label="End")
    ax.legend(fontsize=9)
    ax.set_title("Football Trajectory", fontsize=12)
    plt.tight_layout()

    if output_path is None:
        output_path = csv_path.parent / "ball_trajectory.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── Voronoi Frame Viewer ──────────────────────────────

def generate_voronoi_frame(
    voronoi_json: Path,
    csv_path: Path,
    percentage: float = 50,
    output_path: Optional[Path] = None,
) -> Path:
    """Visualize Voronoi tessellation at a given match percentage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import Voronoi
    from shapely.geometry import Polygon

    with open(voronoi_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames_dict = data.get("frames", {})
    if not frames_dict:
        raise ValueError("No voronoi data")

    frame_keys = sorted(frames_dict.keys(), key=int)
    idx = max(0, min(len(frame_keys) - 1, int(len(frame_keys) * percentage / 100)))
    selected_fn = frame_keys[idx]
    fdata = frames_dict[selected_fn]

    # Build frame-specific team map (NOT global — KMeans labels swap across frames)
    positions = {}
    frame_team = {}  # pid → "home"/"away" for THIS frame only
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = int(row.get("帧号", -1))
            pid = int(row.get("球员ID", -1))
            if fn == int(selected_fn) and pid > 0:
                team_val = int(row.get("队伍", -1))
                if team_val in (0, 1):
                    positions[pid] = (
                        float(row.get("真实X(米)", 0)),
                        68.0 - float(row.get("真实Y(米)", 0)),  # flip to bottom-left origin
                    )
                    frame_team[pid] = "home" if team_val == 0 else "away"

    if len(positions) < 4:
        raise ValueError(f"Not enough players at frame {selected_fn}")

    pts = np.array(list(positions.values()))
    extended = np.vstack([pts,
        pts + [105, 0], pts - [105, 0],
        pts + [0, 68], pts - [0, 68],
        pts + [105, 68], pts - [105, 68],
    ])
    vor = Voronoi(extended)

    fig, ax = plt.subplots(figsize=(12, 7.8))
    _draw_pitch(ax)

    pid_list = list(positions.keys())
    player_vi = fdata.get("player_vi", {})

    for i, player_pid in enumerate(pid_list):
        region_idx = vor.point_region[i]
        region = vor.regions[region_idx]
        if -1 in region or not region:
            continue
        poly = Polygon([vor.vertices[j] for j in region])
        pitch = Polygon([(0, 0), (105, 0), (105, 68), (0, 68)])
        clipped = poly.intersection(pitch)
        if not clipped.is_empty:
            team = frame_team.get(player_pid, "unknown")
            color = "#1E90FF" if team == "home" else "#FF6347"
            try:
                xs, ys = clipped.exterior.xy
                ax.fill(xs, ys, color=color, alpha=0.3, edgecolor="gray", lw=0.5)
            except Exception:
                pass

    for player_pid in pid_list:
        x, y = positions[player_pid]
        team = frame_team.get(player_pid, "unknown")
        color = "#1E90FF" if team == "home" else "#FF6347"
        ax.plot(x, y, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=0.5)
        vi_label = f"{float(player_vi.get(str(player_pid), 0)):.3f}"
        ax.annotate(f"P{player_pid}\n{vi_label}", (x, y), fontsize=6, ha="center",
                    va="bottom", color=color, alpha=0.9)

    ax.set_title(f"Voronoi Tessellation — Frame {selected_fn} ({percentage:.0f}% of match)")

    if output_path is None:
        output_path = voronoi_json.parent / f"voronoi_frame_{int(percentage)}.png"
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ── Merge & Split Utilities ───────────────────────────

def merge_csvs(csv_paths: List[Path], output_path: Path) -> Path:
    """Merge multiple detection CSVs with consistent frame numbering."""
    if len(csv_paths) == 1:
        import shutil
        shutil.copy(csv_paths[0], output_path)
        return output_path

    all_rows = []
    header = None
    global_frame_offset = 0

    for cp in csv_paths:
        with open(cp, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if header is None:
                header = reader.fieldnames
            rows = list(reader)

        seg_max_frame = 0
        for row in rows:
            fn = int(row["帧号"])
            if fn > seg_max_frame:
                seg_max_frame = fn

        for row in rows:
            row["帧号"] = str(int(row["帧号"]) + global_frame_offset)
        all_rows.extend(rows)
        global_frame_offset += seg_max_frame + 1

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(all_rows)

    return output_path


