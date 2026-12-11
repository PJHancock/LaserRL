"""Re-evaluate reflection-bonus checkpoints and record mirror-use metrics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle


def puzzle_from(data):
    return Puzzle(**{**data, "source": tuple(data["source"]),
                     "target": tuple(data["target"]),
                     "solution": tuple(tuple(x) for x in data["solution"]),
                     "obstacles": tuple(tuple(x) for x in data["obstacles"])})


def evaluate(scenes, model, env_config, seed):
    first = puzzle_from(scenes[0]["puzzle"])
    env = ContinuousOpticsEnv(first, **env_config)
    rows = []
    try:
        for index, scene in enumerate(scenes):
            puzzle = puzzle_from(scene["puzzle"])
            obs, _ = env.reset(seed=10000 + index,
                               options={"puzzle": puzzle,
                                        "mirror_poses": scene["mirror_poses"]})
            reflections = 0
            mirrors_ever = set()
            while True:
                action = model.predict(obs, deterministic=True)[0]
                obs, _, terminated, truncated, info = env.step(action)
                reflections += len(info["reflection_hits"])
                mirrors_ever.update(info["reflected_mirrors"])
                if terminated or truncated:
                    break
            rows.append({
                "episode": index,
                "scene_fingerprint": info["scene_fingerprint"],
                "solved": int(terminated),
                "steps": env.steps,
                "mean_mirrors_ever": len(mirrors_ever),
                "both_mirrors_ever": int(len(mirrors_ever) == 2),
                "reflection_events": reflections,
            })
    finally:
        env.close()
    solved = [r for r in rows if r["solved"]]
    return rows, {
        "episodes": len(rows),
        "solve_rate": float(np.mean([r["solved"] for r in rows])),
        "mean_solve_steps": float(np.mean([r["steps"] for r in solved])) if solved else None,
        "mean_mirrors_ever": float(np.mean([r["mean_mirrors_ever"] for r in rows])),
        "both_mirrors_ever_rate": float(np.mean([r["both_mirrors_ever"] for r in rows])),
        "mean_reflection_events": float(np.mean([r["reflection_events"] for r in rows])),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path,
                        default=Path("experiments/runs-controlled-two-mirror-ablations-remaining"))
    args = parser.parse_args()
    banks = json.loads((args.runs / "banks.json").read_text())["reflection_bonus"]
    manifest = json.loads((args.runs / "manifest.json").read_text())
    study = manifest["studies"]["reflection_bonus"]
    summaries = []
    for condition, spec in study["conditions"].items():
        config = study["condition_environments"][condition]
        for seed in manifest["seeds"]:
            run = args.runs / "reflection_bonus" / condition / f"seed-{seed}"
            model = PPO.load(run / "best.zip", device="cpu")
            for split, scenes in (("own_test", banks[condition]["test"]),
                                  ("common_random_endpoints", banks["common_random_endpoints"])):
                rows, stats = evaluate(scenes, model, config, seed)
                write_csv(run / f"reflection-usage-{split}.csv", rows)
                summaries.append({"study": "reflection_bonus", "condition": condition,
                                  "reflection_bonus": spec["reflection_bonus"],
                                  "seed": seed, "split": split, **stats})
            print(f"Evaluated {condition} seed={seed}", flush=True)
    write_csv(args.runs / "reflection-usage-summary.csv", summaries)
    print(f"Saved {args.runs / 'reflection-usage-summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
