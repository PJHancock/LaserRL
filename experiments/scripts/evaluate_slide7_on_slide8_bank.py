"""Evaluate saved slide-7 two-mirror checkpoints on slide-8's own-test bank."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from _project import PROJECT_ROOT
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_experiment import rollout_scenes, summarize

ROOT = PROJECT_ROOT
OUT = ROOT / "experiments/runs-slide7-on-slide8-test"
BANK_PATH = ROOT / "experiments/runs-controlled-two-mirror-ablations-matched/banks.json"
RUNS = {
    "131072": ROOT / "experiments/runs-two-mirror-baseline",
    "262144": ROOT / "experiments/runs-two-mirror-double-steps-only",
}
CONDITIONS = [
    "1_fixed_position_fixed_angle",
    "2_fixed_position_random_angle",
    "3_random_position_fixed_angle",
    "4_random_position_random_angle",
]
ENV_CONFIG = dict(
    max_steps=100,
    max_move=0.05,
    max_rotation=math.pi / 12,
    gamma=0.99,
    step_cost=0.01,
    success_reward=10.0,
    shaping_scale=1.0,
    invalid_cost=0.1,
    max_reflections=32,
    include_reflection_history=False,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    all_banks = json.loads(BANK_PATH.read_text())
    scenes = all_banks["training_duration"]["262144_steps"]["test"]
    bank_sha = hashlib.sha256(json.dumps(scenes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    first = scenes[0]["puzzle"]
    puzzle = Puzzle(
        name=first["name"], source=tuple(first["source"]), source_angle=first["source_angle"],
        target=tuple(first["target"]), target_radius=first["target_radius"],
        mirror_length=first["mirror_length"], obstacles=tuple(tuple(o) for o in first["obstacles"]),
        solution=tuple(tuple(row) for row in first["solution"]),
    )
    env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
    summary_rows = []
    models_meta = []
    try:
        for budget, run_root in RUNS.items():
            for condition in CONDITIONS:
                for seed in range(5):
                    checkpoint = run_root / condition / f"seed-{seed}" / "best.zip"
                    if not checkpoint.is_file():
                        raise FileNotFoundError(checkpoint)
                    model_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    model = PPO.load(checkpoint, device="cpu")
                    observed_shape = tuple(model.observation_space.shape)
                    expected_shape = tuple(env.observation_space.shape)
                    if observed_shape != expected_shape:
                        raise ValueError(
                            f"Observation shape mismatch for {checkpoint}: model {observed_shape}, env {expected_shape}"
                        )
                    rows, _ = rollout_scenes(env, scenes, model, action_seed=90000 + seed * 10000)
                    destination = OUT / budget / condition / f"seed-{seed}"
                    destination.mkdir(parents=True)
                    write_csv(destination / "episodes.csv", rows)
                    metrics = summarize(rows)
                    record = {
                        "training_steps": int(budget), "condition": condition, "seed": seed,
                        "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": model_sha,
                        "test_bank": "slide8_fixed_endpoint_own_test", "test_bank_sha256": bank_sha,
                        "observation_shape": str(observed_shape), **metrics,
                        "mean_invalid_actions": float(np.mean([row["invalid_actions"] for row in rows])),
                    }
                    summary_rows.append(record)
                    models_meta.append({"checkpoint": str(checkpoint.relative_to(ROOT)), "sha256": model_sha})
                    print(
                        f"{budget} {condition} seed={seed} solve_rate={metrics['solve_rate']:.3f}",
                        flush=True,
                    )
    finally:
        env.close()
    write_csv(OUT / "summary.csv", summary_rows)
    manifest = {
        "purpose": "Re-evaluate existing two-mirror slide-7 checkpoints on the exact slide-8 own-test bank; no retraining.",
        "test_bank_source": "experiments/runs-controlled-two-mirror-ablations-matched/banks.json: training_duration/262144_steps/test",
        "test_bank_count": len(scenes), "test_bank_sha256": bank_sha,
        "trained_runs": {budget: str(path.relative_to(ROOT)) for budget, path in RUNS.items()},
        "conditions": CONDITIONS, "seeds": list(range(5)), "checkpoint": "best.zip",
        "action_selection": "deterministic PPO prediction",
        "environment": ENV_CONFIG,
        "models": models_meta,
        "single_mirror_note": "Single-mirror policies were not evaluated: their observation/action spaces do not match this two-mirror bank.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(summary_rows)} evaluations to {OUT}", flush=True)


if __name__ == "__main__":
    main()
