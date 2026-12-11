"""Train start-pose diversity conditions with slide-8 observation and evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import PROJECT_ROOT
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_experiment import rollout_scenes, summarize

ROOT = PROJECT_ROOT
OUT = ROOT / "experiments/runs-two-mirror-start-diversity-history-aligned"
BANK_PATH = ROOT / "experiments/runs-controlled-two-mirror-ablations-matched/banks.json"
CONTROL_ROOT = ROOT / "experiments/runs-controlled-two-mirror-ablations-matched/training_duration"
CONDITIONS = {
    "1_fixed_position_fixed_angle": {"position": "fixed", "angle": "fixed"},
    "2_fixed_position_random_angle": {"position": "fixed", "angle": "random"},
    "3_random_position_fixed_angle": {"position": "random", "angle": "fixed"},
    "4_random_position_random_angle": {"position": "random", "angle": "random"},
}
FIXED_POSITIONS = np.asarray(((0.30, 0.50), (0.30, 0.80)))
FIXED_ANGLES = np.asarray((0.0, 0.0))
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
    include_reflection_history=True,
)
PPO_CONFIG = dict(n_steps=1024, batch_size=64, learning_rate=3e-4,
                  gamma=0.99, n_epochs=10, device="cpu")


def digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def sample_start(env, rng, condition):
    """Use the original slide-7 distribution for each condition."""
    for _ in range(20_000):
        xy = FIXED_POSITIONS.copy() if condition["position"] == "fixed" else rng.uniform(0, 1, size=(2, 2))
        angles = FIXED_ANGLES.copy() if condition["angle"] == "fixed" else rng.uniform(0, math.pi, size=2)
        poses = np.column_stack((xy, angles))
        try:
            poses = env.validate_poses(poses)
        except ValueError:
            continue
        if not env.trace_beam(poses)["solved"]:
            return poses
    raise RuntimeError("Could not sample a legal unsolved start pose")


class StartDistributionEnv(ContinuousOpticsEnv):
    def __init__(self, puzzle, condition):
        super().__init__(puzzle, **ENV_CONFIG)
        self.condition = condition

    def reset(self, *, seed=None, options=None):
        # Initialize/reseed Gym's RNG without consuming a sampled training pose.
        super().reset(seed=seed, options={"mirror_poses": np.column_stack((FIXED_POSITIONS, FIXED_ANGLES))})
        pose = sample_start(self, self.np_random, self.condition)
        return super().reset(options={"mirror_poses": pose})


def make_puzzle(scene):
    data = scene["puzzle"]
    return Puzzle(
        name=data["name"], source=tuple(data["source"]), source_angle=data["source_angle"],
        target=tuple(data["target"]), target_radius=data["target_radius"],
        mirror_length=data["mirror_length"], obstacles=tuple(tuple(x) for x in data["obstacles"]),
        solution=tuple(tuple(x) for x in data["solution"]),
    )


def evaluate_checkpoint(env, scenes, checkpoint, seed):
    model = PPO.load(checkpoint, device="cpu")
    if tuple(model.observation_space.shape) != tuple(env.observation_space.shape):
        raise ValueError(f"Observation mismatch for {checkpoint}: {model.observation_space.shape} vs {env.observation_space.shape}")
    rows, _ = rollout_scenes(env, scenes, model, action_seed=90000 + seed * 10000)
    return rows


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--eval-interval", type=int, default=16384)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    seeds = [int(x) for x in args.seeds.split(",")]
    if len(seeds) != len(set(seeds)):
        parser.error("Seeds must be distinct")

    banks = json.loads(BANK_PATH.read_text())["training_duration"]
    validation = banks["262144_steps"]["validation"]
    test = banks["262144_steps"]["test"]
    validation_sha, test_sha = digest(validation), digest(test)
    puzzle = make_puzzle(test[0])
    args.output.mkdir(parents=True)
    summary = []
    history_models = []
    reused_models = []

    # Reuse these exact checkpoints so the matched random/random baseline
    # agrees seed-for-seed with slide 8's training-duration experiment.
    for budget in (131072, 262144):
        for seed in seeds:
            checkpoint = CONTROL_ROOT / f"{budget}_steps" / f"seed-{seed}" / "best.zip"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
            rows = evaluate_checkpoint(env, test, checkpoint, seed)
            env.close()
            metrics = summarize(rows)
            dest = args.output / str(budget) / "4_random_position_random_angle" / f"seed-{seed}"
            dest.mkdir(parents=True)
            write_csv(dest / "episodes.csv", rows)
            summary.append({
                "training_steps": budget, "condition": "4_random_position_random_angle", "seed": seed,
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "reused_slide8_checkpoint": True, "observation_shape": "(18,)",
                "test_bank_sha256": test_sha, **metrics,
            })
            reused_models.append({"budget": budget, "seed": seed,
                                  "checkpoint": str(checkpoint.relative_to(ROOT)),
                                  "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
            print(f"REUSED {budget} 4_random_position_random_angle seed={seed} solve_rate={metrics['solve_rate']:.3f}", flush=True)
            write_csv(args.output / "summary.csv", summary)

    # Fresh policies for the remaining start-pose distributions, with the same
    # reflection-history input, PPO settings, validation scenes, and test scenes.
    for budget in (131072, 262144):
        for condition_name, condition in list(CONDITIONS.items())[:3]:
            for seed in seeds:
                run = args.output / str(budget) / condition_name / f"seed-{seed}"
                run.mkdir(parents=True)
                env = Monitor(StartDistributionEnv(puzzle, condition), str(run / "training.monitor.csv"),
                             info_keywords=("solved", "miss_distance"))
                model = PPO("MlpPolicy", env, seed=seed, verbose=0, **PPO_CONFIG)
                history = []
                last = 0

                class Validation(BaseCallback):
                    def __init__(self):
                        super().__init__()
                        self.best = (-1.0, float("-inf"))

                    def evaluate_now(self):
                        val_env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
                        rows, _ = rollout_scenes(val_env, validation, self.model,
                                                 action_seed=90000 + seed * 10000)
                        val_env.close()
                        stats = summarize(rows)
                        history.append({"steps": self.num_timesteps, **stats})
                        write_csv(run / "validation.csv", history)
                        score = (stats["solve_rate"], stats["mean_return"])
                        if score > self.best:
                            self.best = score
                            self.model.save(run / "best")
                            (run / "best.json").write_text(json.dumps({"steps": self.num_timesteps, **stats}, indent=2) + "\n")
                        print(f"TRAIN {budget} {condition_name} seed={seed} steps={self.num_timesteps} validation={stats['solve_rate']:.3f}", flush=True)

                    def _on_training_start(self):
                        self.evaluate_now()

                    def _on_step(self):
                        nonlocal last
                        if self.num_timesteps - last >= args.eval_interval and self.num_timesteps < budget:
                            self.evaluate_now()
                            last = self.num_timesteps
                        return True

                    def _on_training_end(self):
                        self.evaluate_now()

                started = time.perf_counter()
                model.learn(total_timesteps=budget, callback=Validation())
                model.save(run / "final")
                best_model = PPO.load(run / "best.zip", device="cpu")
                eval_env = ContinuousOpticsEnv(puzzle, **ENV_CONFIG)
                rows, _ = rollout_scenes(eval_env, test, best_model, action_seed=90000 + seed * 10000)
                eval_env.close()
                metrics = summarize(rows)
                write_csv(run / "episodes.csv", rows)
                checkpoint = run / "best.zip"
                summary.append({
                    "training_steps": budget, "condition": condition_name, "seed": seed,
                    "checkpoint": str(checkpoint.relative_to(ROOT)),
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "reused_slide8_checkpoint": False, "observation_shape": str(best_model.observation_space.shape),
                    "test_bank_sha256": test_sha, **metrics,
                })
                history_models.append({"budget": budget, "condition": condition_name, "seed": seed,
                                       "checkpoint": str(checkpoint.relative_to(ROOT)),
                                       "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
                (run / "runtime.json").write_text(json.dumps({
                    "environment_steps": model.num_timesteps,
                    "seconds": time.perf_counter() - started,
                    "selected_checkpoint": "best",
                }, indent=2) + "\n")
                env.close()
                write_csv(args.output / "summary.csv", summary)

    # Keep the summary complete throughout the run and record provenance.
    write_csv(args.output / "summary.csv", summary)
    manifest = {
        "purpose": "Align slide-7 two-mirror start-pose conditions with slide-8 observation, PPO, validation, and test setup.",
        "reused_baseline": "Slide-8 training-duration checkpoints reused for random-position/random-angle at both budgets; this guarantees seed-wise equality for those cells.",
        "training_start_distribution": "Original slide-7 condition-specific sampling; random values sampled independently then rejected if illegal or already solved.",
        "observation_note": "All models receive one binary first-reflection-history flag per mirror; values reset each episode and stay true after that mirror first reflects the beam.",
        "environment": ENV_CONFIG, "ppo": PPO_CONFIG, "seeds": seeds,
        "budgets": [131072, 262144], "validation_interval": args.eval_interval,
        "validation_count": len(validation), "test_count": len(test),
        "validation_bank_sha256": validation_sha, "test_bank_sha256": test_sha,
        "validation_bank_source": "experiments/runs-controlled-two-mirror-ablations-matched/banks.json:training_duration/262144_steps/validation",
        "test_bank_source": "experiments/runs-controlled-two-mirror-ablations-matched/banks.json:training_duration/262144_steps/test",
        "checkpoint_selection": "Highest validation solve rate; ties use higher mean return; exact ties keep earliest.",
        "reused_checkpoints": reused_models, "new_checkpoints": history_models,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Finished {len(summary)} aligned model evaluations: {args.output}", flush=True)


if __name__ == "__main__":
    main()
