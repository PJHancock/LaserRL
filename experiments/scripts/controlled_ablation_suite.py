"""Independent, controlled two-mirror ablations for reward and endpoint effects.

Every study trains its own baseline and treatment models from fresh PPO
initializations. No checkpoints or evaluation banks are imported from older
runs. All models use the same two-mirror board, random unsolved mirror starts,
PPO settings, seeds, and training budget. Endpoint randomization is varied only
in its dedicated study.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from _project import source_path
from optics_env import ContinuousOpticsEnv, Puzzle
from optics_generation import RandomSceneGenerator
from optics_experiment import rollout_scenes, summarize


BASE_PUZZLE = Puzzle(
    name="controlled-two-mirror-no-obstacles",
    source=(0.08, 0.50), source_angle=0.0, target=(0.80, 0.82),
    obstacles=(),
    solution=((0.30, 0.50, math.pi / 4),
              (0.30, 0.80, (math.pi / 2 + math.atan2(0.02, 0.50)) / 2)),
)
ENV_BASE = dict(max_steps=100, gamma=0.99, shaping_scale=1.0,
                max_move=0.05, max_rotation=math.pi / 12, step_cost=0.01,
                success_reward=10.0, invalid_cost=0.1, max_reflections=32,
                translation_cost=0.0, rotation_cost=0.0, reflection_bonus=0.0,
                include_reflection_history=True)
PPO_CONFIG = dict(n_steps=1024, batch_size=64, learning_rate=3e-4,
                  gamma=0.99, n_epochs=10, device="cpu")

# The 0-valued entry is the independently trained baseline for each study.
STUDIES = {
    "movement_penalty": {
        "conditions": {
            "control": {"translation_cost": 0.0, "rotation_cost": 0.0},
            "very_low": {"translation_cost": 0.1, "rotation_cost": 0.02},
            "low": {"translation_cost": 0.5, "rotation_cost": 0.1},
            "medium": {"translation_cost": 1.0, "rotation_cost": 0.2},
            "high": {"translation_cost": 2.0, "rotation_cost": 0.4},
            "very_high": {"translation_cost": 5.0, "rotation_cost": 1.0},
        },
        "variable": "movement_penalty",
    },
    "reflection_bonus": {
        "conditions": {
            "control": {"reflection_bonus": 0.0},
            "bonus_0_1": {"reflection_bonus": 0.1},
            "bonus_0_5": {"reflection_bonus": 0.5},
            "bonus_1_0": {"reflection_bonus": 1.0},
        },
        "variable": "distinct_mirror_reflection_bonus",
    },
    "step_cost": {
        "conditions": {
            "control_0_01": {"step_cost": 0.01},
            "higher_0_1": {"step_cost": 0.1},
        },
        "variable": "per_step_penalty",
    },
    "training_duration": {
        "conditions": {
            "131072_steps": {"timesteps": 131072},
            "262144_steps": {"timesteps": 262144},
        },
        "variable": "training_budget",
    },
    "endpoint_randomization": {
        "conditions": {
            "fixed_source_fixed_goal": {"source": "fixed", "goal": "fixed"},
            "fixed_source_random_goal": {"source": "fixed", "goal": "random"},
            "random_source_fixed_goal": {"source": "random", "goal": "fixed"},
            "random_source_random_goal": {"source": "random", "goal": "random"},
        },
        "variable": "training_endpoint_distribution",
    },
}


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def endpoint_scene_generator(spec):
    """Return a generator that changes only the requested endpoints."""
    fixed_source = (0.08, 0.50)
    fixed_goal = (0.80, 0.82)

    def generate(rng):
        last_error = None
        for _ in range(64):
            if spec["source"] == "random":
                wall = int(rng.integers(4))
                p = float(rng.uniform(0.1, 0.9))
                source, angle = (((0.0, p), 0.0), ((1.0, p), math.pi),
                                 ((p, 0.0), math.pi / 2), ((p, 1.0), -math.pi / 2))[wall]
            else:
                source, angle = fixed_source, 0.0
            goal = (tuple(rng.uniform(0.08, 0.92, size=2))
                    if spec["goal"] == "random" else fixed_goal)
            generator = RandomSceneGenerator(
                box_count=0, mirror_count=2, source=source, source_angle=angle,
                target=goal, target_radius=BASE_PUZZLE.target_radius,
                mirror_length=BASE_PUZZLE.mirror_length,
                randomize_source_target=False, max_attempts=3000,
            )
            try:
                return generator(rng)
            except (RuntimeError, ValueError) as error:
                last_error = error
        raise RuntimeError("Could not sample endpoints with a valid two-mirror witness") from last_error

    return generate


def puzzle_for(study, spec, rng):
    if study == "endpoint_randomization":
        return endpoint_scene_generator(spec)(rng)
    return BASE_PUZZLE


def make_bank(seed, count, study, spec, env_config):
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(count):
        puzzle = puzzle_for(study, spec, rng)
        env = ContinuousOpticsEnv(puzzle, **env_config)
        pose = env.sample_poses(rng)
        scenes.append({"puzzle": asdict(puzzle), "mirror_poses": pose.tolist()})
        env.close()
    return scenes


class TrainingEnv(ContinuousOpticsEnv):
    def __init__(self, study, spec, env_config):
        self.study = study
        self.scene_rng = None
        endpoints_vary = (study == "endpoint_randomization"
                          and (spec["source"] == "random" or spec["goal"] == "random"))
        scene_generator = endpoint_scene_generator(spec) if endpoints_vary else None
        super().__init__(BASE_PUZZLE, scene_generator=scene_generator, **env_config)

    def reset(self, *, seed=None, options=None):
        return super().reset(seed=seed, options=options)


def evaluate(scenes, config, model, seed):
    puzzle_data = scenes[0]["puzzle"]
    puzzle = Puzzle(**{**puzzle_data,
                       "source": tuple(puzzle_data["source"]),
                       "target": tuple(puzzle_data["target"]),
                       "solution": tuple(tuple(x) for x in puzzle_data["solution"]),
                       "obstacles": tuple(tuple(x) for x in puzzle_data["obstacles"])})
    env = ContinuousOpticsEnv(puzzle, **config)
    try:
        rows, _ = rollout_scenes(env, scenes, model,
                                 action_seed=90000 + seed * 10000)
        return rows
    finally:
        env.close()


def validate_args(parser, args):
    seeds = [int(s) for s in args.seeds.split(",") if s]
    if not seeds or len(seeds) != len(set(seeds)):
        parser.error("Provide distinct integer seeds")
    if args.timesteps < 1024 or args.timesteps % 1024:
        parser.error("Timesteps must be a positive multiple of 1024")
    if args.eval_interval < 1:
        parser.error("Evaluation interval must be positive")
    if args.studies != "all":
        selected = [s for s in args.studies.split(",") if s]
        if not selected or len(selected) != len(set(selected)) or any(s not in STUDIES for s in selected):
            parser.error(f"Choose all or a comma-separated subset of: {', '.join(STUDIES)}")
    return seeds, list(STUDIES) if args.studies == "all" else selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="experiments/runs-controlled-two-mirror-ablations")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--timesteps", type=int, default=262144)
    parser.add_argument("--eval-interval", type=int, default=16384)
    parser.add_argument("--studies", default="all",
                        help=f"all or a subset: {', '.join(STUDIES)}")
    parser.add_argument("--validation-count", type=int, default=64)
    parser.add_argument("--test-count", type=int, default=128)
    args = parser.parse_args()
    seeds, studies = validate_args(parser, args)
    if min(args.validation_count, args.test_count) < 1:
        parser.error("Evaluation bank sizes must be positive")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    study_banks = {}
    manifests = {}
    base_validation = make_bank(41000, args.validation_count,
                                "movement_penalty", {}, ENV_BASE)
    base_test = make_bank(42000, args.test_count,
                          "movement_penalty", {}, ENV_BASE)
    common_spec = {"source": "random", "goal": "random"}
    common_endpoint_validation = make_bank(
        43000, args.validation_count, "endpoint_randomization",
        common_spec, ENV_BASE)
    common_endpoint_test = make_bank(
        44000, args.test_count, "endpoint_randomization",
        common_spec, ENV_BASE)
    for study in studies:
        settings = STUDIES[study]
        study_banks[study] = {}
        envs = {}
        for condition_index, (name, spec) in enumerate(settings["conditions"].items()):
            config = dict(ENV_BASE)
            if study != "endpoint_randomization":
                config.update({k: v for k, v in spec.items() if k in config})
            else:
                config.update({"source": spec["source"], "goal": spec["goal"]})
            env_config = {k: v for k, v in config.items()
                          if k in ENV_BASE}
            envs[name] = env_config
            if study == "endpoint_randomization":
                # Select checkpoints on one shared transfer-validation bank.
                val = common_endpoint_validation
                if name == "fixed_source_fixed_goal":
                    own = base_test
                else:
                    own = make_bank(45000 + condition_index, args.test_count,
                                    study, spec, env_config)
            else:
                # Every level in a reward or duration study uses exactly the
                # same validation and held-out fixed-endpoint start poses.
                val, own = base_validation, base_test
            study_banks[study][name] = {"validation": val, "test": own}
        study_banks[study]["common_random_validation"] = common_endpoint_validation
        study_banks[study]["common_random_endpoints"] = common_endpoint_test
        manifests[study] = {"variable": settings["variable"],
                            "conditions": settings["conditions"],
                            "condition_environments": envs}

    banks_path = root / "banks.json"
    write_json(banks_path, study_banks)
    source_files = ["experiments/scripts/controlled_ablation_suite.py",
                    "src/optics_env.py", "src/optics_generation.py",
                    "src/optics_experiment.py"]
    manifest = {
        "format": "controlled-two-mirror-independent-ablations-v1",
        "puzzle": asdict(BASE_PUZZLE), "studies": manifests,
        "common_environment": ENV_BASE, "ppo": PPO_CONFIG,
        "training_start_distribution": "uniformly sampled legal unsolved joint poses for both mirrors",
        "observation_note": "Per-mirror first-reflection history bits are included in every condition so the reflection-bonus ablation keeps identical policy input dimensions.",
        "evaluation_bank_note": "Reward and duration levels within each study share identical validation and own-test scenes. Endpoint-randomization checkpoints are selected on a shared randomized-endpoint validation bank; all four policies share the same randomized-endpoint test bank.",
        "seeds": seeds, "timesteps_per_model": args.timesteps,
        "validation_interval": args.eval_interval,
        "validation_count": args.validation_count, "test_count": args.test_count,
        "models_are_fresh_per_study_and_condition": True,
        "checkpoint_selection": "highest validation solve rate; ties use higher validation mean return; exact ties keep earliest",
        "source_sha256": {name: hashlib.sha256(source_path(name).read_bytes()).hexdigest()
                          for name in source_files},
        "bank_sha256": hashlib.sha256(banks_path.read_bytes()).hexdigest(),
        "software": {name: importlib.metadata.version(name)
                     for name in ["numpy", "gymnasium", "stable-baselines3", "torch"]},
    }
    write_json(root / "manifest.json", manifest)

    for study in studies:
        settings = STUDIES[study]
        for condition, spec in settings["conditions"].items():
            config = dict(ENV_BASE)
            if study != "endpoint_randomization":
                config.update({k: v for k, v in spec.items() if k in config})
            bank_data = study_banks[study][condition]
            for seed in seeds:
                run = root / study / condition / f"seed-{seed}"
                run.mkdir(parents=True)
                model_timesteps = int(spec.get("timesteps", args.timesteps))
                env = Monitor(TrainingEnv(study, spec, config),
                             str(run / "training.monitor.csv"),
                             info_keywords=("solved", "miss_distance"))
                model = PPO("MlpPolicy", env, seed=seed, verbose=0, **PPO_CONFIG)

                class Validation(BaseCallback):
                    def __init__(self):
                        super().__init__()
                        self.best = (-1.0, float("-inf"))
                        self.history = []
                        self.last = 0

                    def evaluate_now(self):
                        rows = evaluate(bank_data["validation"], config, self.model, seed)
                        stats = summarize(rows)
                        self.history.append({"steps": self.num_timesteps, **stats})
                        write_csv(run / "validation.csv", self.history)
                        score = (stats["solve_rate"], stats["mean_return"])
                        if score > self.best:
                            self.best = score
                            self.model.save(run / "best")
                            write_json(run / "best.json", {"steps": self.num_timesteps, **stats})
                        print(f"{study}/{condition} seed={seed} steps={self.num_timesteps} "
                              f"validation={stats['solve_rate']:.3f}", flush=True)

                    def _on_training_start(self):
                        self.evaluate_now()

                    def _on_step(self):
                        if (self.num_timesteps - self.last >= args.eval_interval
                                and self.num_timesteps < model_timesteps):
                            self.evaluate_now()
                            self.last = self.num_timesteps
                        return True

                    def _on_training_end(self):
                        self.evaluate_now()

                started = time.perf_counter()
                model.learn(total_timesteps=model_timesteps, callback=Validation())
                model.save(run / "final")
                best = PPO.load(run / "best.zip", device="cpu")
                all_eval = [
                    ("own_test", bank_data["test"]),
                    ("common_random_endpoints", study_banks[study]["common_random_endpoints"]),
                ]
                for split, scenes in all_eval:
                    rows = evaluate(scenes, config, best, seed)
                    write_csv(run / f"ppo-{split}.csv", rows)
                    summary_row = {"study": study, "condition": condition,
                                   "seed": seed, "policy": "ppo", "split": split,
                                   **spec, **summarize(rows)}
                    summary_path = root / "summary.csv"
                    previous = []
                    if summary_path.exists():
                        with summary_path.open(newline="") as f:
                            previous = list(csv.DictReader(f))
                    previous.append(summary_row)
                    write_csv(summary_path, previous)
                    write_json(root / "summary.json", previous)
                write_json(run / "runtime.json", {
                    "environment_steps": model.num_timesteps,
                    "seconds": time.perf_counter() - started,
                    "selected_checkpoint": "best",
                })
                env.close()
    print(f"Finished: {root}", flush=True)


if __name__ == "__main__":
    main()
