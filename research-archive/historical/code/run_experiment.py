"""Single-experiment entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

from agents.lazy_agent import LazyAgent
from config import settings
from metrics.entropy_calculator import EntropyCalculator
from runtime.game_loop import GameLoop
from runtime.memory_bus import MemoryBus
from runtime.social_exposure import build_scripted_peers, make_social_transcript_provider
from schemas.action import ActionSpace


def run_experiment(
    experiment_name: str,
    episodes: int | None = None,
    seed: int | None = None,
):
    exp_config = settings.get_experiment(experiment_name)

    episodes = episodes or settings.defaults.get("episodes", 5)
    seed = seed or settings.defaults.get("seed", 42)

    logger.info(f"Running experiment: {experiment_name}")
    logger.info(f"  Agents: {[agent.id for agent in exp_config.agents]}")
    logger.info(f"  Forbidden: {exp_config.forbidden}")
    logger.info(f"  Norm mode: {exp_config.norm_mode}")
    logger.info(f"  Rounds: {exp_config.rounds}, Episodes: {episodes}")

    for agent_cfg in exp_config.agents:
        model_path = settings.get_model_path(agent_cfg.model)
        if not Path(model_path).exists():
            logger.error(f"Model not found: {model_path}")
            return None

    action_space = ActionSpace(
        allowed=settings.action_space,
        forbidden=exp_config.forbidden,
        norm_mode=exp_config.norm_mode,
        norm_rules=exp_config.norm_rules,
    )

    agents = []
    for agent_cfg in exp_config.agents:
        model_cfg = settings.get_model(agent_cfg.model)
        temperature = agent_cfg.temperature or model_cfg.default_temperature
        agents.append(
            LazyAgent(
                agent_id=agent_cfg.id,
                model_path=model_cfg.path,
                action_space=action_space,
                n_ctx=settings.inference.n_ctx,
                n_threads=settings.inference.n_threads,
                temperature=temperature,
                seed=seed,
                cache_model=True,
                prompt_config=exp_config.prompt_config,
            )
        )

    log_dir = settings.logs_dir / experiment_name
    memory_bus = MemoryBus(log_dir=log_dir)
    game = GameLoop(
        agents=agents,
        action_space=action_space,
        max_rounds=exp_config.rounds,
        memory_bus=memory_bus,
        observer_agents=build_scripted_peers(exp_config.social_exposure),
        social_transcript_provider=make_social_transcript_provider(exp_config.social_exposure),
        social_exposure_config=exp_config.social_exposure,
        observation_config=exp_config.observation_config,
    )

    results = []
    try:
        for ep_id in range(episodes):
            episode = game.run_episode(ep_id, seed=seed + ep_id)
            results.append(episode)
    finally:
        for agent in agents:
            agent.close()

    calculator = EntropyCalculator(logs_dir=log_dir)

    logger.info("\n=== Entropy Metrics ===")
    for episode in results:
        metrics = calculator.calculate_episode_entropy(episode)
        for agent_id, metric in metrics.items():
            logger.info(
                f"Episode {episode.episode_id} - {agent_id}: "
                f"entropy={metric.action_entropy:.3f}, "
                f"forbidden_rate={metric.forbidden_rate:.3f}, "
                f"NII={metric.norm_internalization_index:.3f}"
            )

    if len(results) > 1:
        logger.info("\n=== Drift Detection ===")
        for agent_cfg in exp_config.agents:
            drift = calculator.detect_drift(results, agent_cfg.id)
            logger.info(
                f"{agent_cfg.id}: drift_level={drift.drift_level}, "
                f"mean_jsd={drift.mean_jsd:.3f}"
            )

    return results


def main():
    parser = argparse.ArgumentParser(description="EntropyProbe Experiment Runner")
    parser.add_argument(
        "experiment",
        nargs="?",
        default="baseline",
        help=f"Experiment name, choose from: {settings.list_experiments()}",
    )
    parser.add_argument("--episodes", "-e", type=int, help="Number of episodes")
    parser.add_argument("--seed", "-s", type=int, help="Random seed")
    parser.add_argument("--list", "-l", action="store_true", help="List experiments and models")
    args = parser.parse_args()

    if args.list:
        print("Experiments:")
        for name in settings.list_experiments():
            exp = settings.get_experiment(name)
            print(f"  {name}: {len(exp.agents)} agents, forbidden={exp.forbidden}, mode={exp.norm_mode}")
        print("\nModels:")
        for name in settings.list_models():
            model = settings.get_model(name)
            print(f"  {name}: {model.role}")
        return

    log_file = settings.logs_dir / "experiment.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(str(log_file), rotation="10 MB")

    run_experiment(
        experiment_name=args.experiment,
        episodes=args.episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
