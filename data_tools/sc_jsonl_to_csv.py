#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SkillCorner tracking (jsonl) -> BlueDream detection CSV.

The BlueDream backend consumes a CSV with the columns

    帧号, 球员ID, 真实X(米), 真实Y(米), 队伍

where 队伍 is 0 (home) / 1 (away), the pitch is 105x68 m, and (真实X, 真实Y)
uses the *image* convention (origin top-left).  `data_tools/csv2json.py` flips
Y back to a bottom-left origin, so this script emits 真实Y = 34 - y_sc.

SkillCorner stores positions in metres, centred on the pitch (x in [-52.5, 52.5],
y in [-34, 34]).  Only players actually on the pitch at a given frame have a
position, so substitutes appear only after they come on - which is exactly the
node set the paper's clustering works with.

Usage
-----
    python -m data_tools.sc_jsonl_to_csv \
        --tracking data/raw/1886347/1886347_tracking_extrapolated.jsonl \
        --match    data/raw/1886347/1886347_match.json \
        --out      work/1886347.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
HOME, AWAY = 0, 1


def load_team_ids(match_json: Path) -> tuple[int, int]:
    meta = json.loads(match_json.read_text(encoding="utf-8-sig"))
    return int(meta["home_team"]["id"]), int(meta["away_team"]["id"])


def convert(tracking_jsonl: Path, match_json: Path, out_csv: Path,
            stride: int = 1, fps: float = 10.0) -> dict:
    home_id, away_id = load_team_ids(match_json)
    # player_id -> 0/1 ; built from the match roster so we never depend on order
    meta = json.loads(match_json.read_text(encoding="utf-8-sig"))
    team_of = {}
    for p in meta["players"]:
        tid = int(p["team_id"])
        if tid == home_id:
            team_of[int(p["id"])] = HOME
        elif tid == away_id:
            team_of[int(p["id"])] = AWAY

    rows = []
    frame_no = 0          # output index, strictly increasing across periods
    kept = 0
    with open(tracking_jsonl, encoding="utf-8") as f:
        for line in f:
            fr = json.loads(line)
            if fr.get("period") is None or not fr.get("player_data"):
                continue
            if frame_no % stride:
                frame_no += 1
                continue
            n_on = 0
            for p in fr["player_data"]:
                pid = int(p["player_id"])
                team = team_of.get(pid)
                if team is None or p.get("x") is None or p.get("y") is None:
                    continue
                x = float(p["x"]) + PITCH_LENGTH / 2.0
                y = PITCH_WIDTH / 2.0 - float(p["y"])     # -> bottom-left origin
                if not (0.0 <= x <= PITCH_LENGTH and 0.0 <= y <= PITCH_WIDTH):
                    continue
                rows.append((kept, pid, f"{x:.3f}", f"{y:.3f}", team))
                n_on += 1
            if n_on >= 2:
                kept += 1
            frame_no += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["帧号", "球员ID", "真实X(米)", "真实Y(米)", "队伍"])
        w.writerows(rows)

    info = {"frames": kept, "rows": len(rows), "fps": fps,
            "duration_s": round(kept / fps, 2), "rows_per_frame": round(len(rows) / max(kept, 1), 2)}
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking", required=True)
    ap.add_argument("--match", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--fps", type=float, default=10.0)
    args = ap.parse_args()
    info = convert(Path(args.tracking), Path(args.match), Path(args.out),
                   stride=args.stride, fps=args.fps)
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
