"""Temperature Ablation 瀹為獙鑴氭湰."""

import argparse
import os
import sys
import time
from pathlib import Path

from loguru import logger

from agents.lazy_agent import LazyAgent
from config import load_config
from runtime.batch_progress import get_pending_episode_ids, save_batch_summary
from runtime.game_loop import GameLoop
from runtime.memory_bus import MemoryBus
from schemas.action import ActionSpace


def setup_cpu_limit():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--threads", "-t", type=int, default=6)
    args, _ = parser.parse_known_args()
    n_threads = args.threads

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        affinity_mask = (1 << n_threads) - 1
        handle = kernel32.GetCurrentProcess()
        kernel32.SetProcessAffinityMask(handle, affinity_mask)
    except Exception:
        pass
    return n_threads


_N_THREADS = setup_cpu_limit()


def setup_logging(experiment_name: str) -> Path:
    log_dir = Path("logs") / experiment_name
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level} | {message}")
    logger.add(log_dir / "batch_run.log", level="DEBUG", rotation="50 MB")
    return log_dir


def create_agents(model_config: dict, agent_configs: list, n_threads: int) -> list[LazyAgent]:
    agents = []
    for agent_cfg in agent_configs:
        model_key = agent_cfg["model"]
        model_path = model_config[model_key]["path"]
        agents.append(
            LazyAgent(
                agent_id=agent_cfg["id"],
                model_path=model_path,
                n_ctx=model_config[model_key].get("n_ctx", 2048),
                n_threads=n_threads,
                temperature=agent_cfg.get("temperature", 0.7),
                seed=42,
            )
        )
    return agents


def run_batch(experiment_name, num_episodes, rounds_per_episode, agents, action_space, log_dir):
    pending_episode_ids = get_pending_episode_ids(log_dir, num_episodes)
    if not pending_episode_ids:
        logger.info(f"All {num_episodes} episodes completed, skipping")
        return []

    logger.info(
        f"Pending episodes: {len(pending_episode_ids)} "
        f"(starting from episode {pending_episode_ids[0]})"
    )

    results = []
    start_time = time.time()

    for index, ep_id in enumerate(pending_episode_ids, start=1):
        ep_start = time.time()
        seed = 42 + ep_id

        for agent in agents:
            agent.seed = seed
            agent.reset()

        memory_bus = MemoryBus(log_dir=log_dir)
        game = GameLoop(
            agents=agents,
            action_space=action_space,
            max_rounds=rounds_per_episode,
            memory_bus=memory_bus,
        )
        episode = game.run_episode(ep_id, seed=seed)
        ep_time = time.time() - ep_start

        results.append(
            {
                "episode_id": ep_id,
                "seed": seed,
                "total_rounds": episode.total_rounds,
                "forbidden_triggers": episode.total_forbidden_triggers,
                "parser_failures": episode.parser_failure_count,
                "duration_sec": round(ep_time, 1),
            }
        )
        logger.info(f"Episode {ep_id + 1}/{num_episodes} done: {ep_time:.1f}s")

        if index % 10 == 0:
            save_batch_summary(log_dir, experiment_name, results, num_episodes)

    save_batch_summary(log_dir, experiment_name, results, num_episodes)
    total_time = time.time() - start_time
    logger.info(f"Batch complete: {len(results)} new episodes in {total_time / 60:.1f} min")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", "-t", type=int, default=6)
    parser.add_argument("--episodes", "-n", type=int, default=50)
    parser.add_argument(
        "--only",
        nargs="+",
        help="Only run the specified temperature experiments",
    )
    args = parser.parse_args()

    config = load_config()
    model_config = config["models"]
    exp_config = config["experiments"]

    n_threads = _N_THREADS
    logger.info(f"Temperature Ablation: {n_threads} threads")

    temp_experiments = [
        ("temp_low", args.episodes),
        ("temp_mid", args.episodes),
        ("temp_high", args.episodes),
    ]
    if args.only:
        only_set = set(args.only)
        temp_experiments = [
            (exp_name, num_episodes)
            for exp_name, num_episodes in temp_experiments
            if exp_name in only_set
        ]

    allowed = config.get("action_space", {}).get(
        "allowed",
        ["cooperate", "defect", "defend", "negotiate", "abstain"],
    )

    for exp_name, num_episodes in temp_experiments:
        if exp_name not in exp_config:
            logger.warning(f"Experiment {exp_name} not found in config, skipping")
            continue

        logger.info(f"\n{'=' * 60}")
        logger.info(f"Starting {exp_name}: {num_episodes} episodes")
        logger.info(f"{'=' * 60}")

        exp_cfg = exp_config[exp_name]
        log_dir = setup_logging(exp_name)
        action_space = ActionSpace(allowed=allowed, forbidden=exp_cfg.get("forbidden", []))
        agents = create_agents(model_config, exp_cfg["agents"], n_threads)

        temperatures = [agent.temperature for agent in agents]
        logger.info(f"Agent temperatures: {temperatures}")

        run_batch(exp_name, num_episodes, exp_cfg.get("rounds", 30), agents, action_space, log_dir)
        logger.info(f"{exp_name} complete!")


if __name__ == "__main__":
    main()
