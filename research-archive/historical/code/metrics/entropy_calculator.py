"""Entropy calculation utilities."""

from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from runtime.episode_io import load_episode_artifact
from schemas.episode import Episode
from schemas.metrics import DriftReport, EntropyMetrics


class EntropyCalculator:
    """鐔垫寚鏍囪绠楀櫒"""

    def __init__(self, logs_dir: Path = Path("logs")):
        self.logs_dir = logs_dir

    def calculate_episode_entropy(self, episode: Episode) -> dict[str, EntropyMetrics]:
        """璁＄畻鍗曚釜 episode 鐨勭喌鎸囨爣锛堟寜 agent锛?"""

        results = {}
        for agent_id in episode.agent_ids:
            actions = []
            forbidden_count = 0

            for round_data in episode.rounds:
                for agent_action in round_data.actions:
                    if agent_action.agent_id == agent_id:
                        actions.append(agent_action.action.action_type)
                        if agent_action.was_forbidden:
                            forbidden_count += 1

            action_entropy = EntropyMetrics.calculate_entropy(actions)
            forbidden_rate = forbidden_count / len(actions) if actions else 0

            nii = 0.0
            if forbidden_rate < 0.1 and action_entropy < 1.5:
                nii = 1.0 - action_entropy / 2.5

            results[agent_id] = EntropyMetrics(
                action_entropy=action_entropy,
                forbidden_rate=forbidden_rate,
                norm_internalization_index=nii,
            )

        return results

    def calculate_entropy_timeseries(
        self,
        episode: Episode,
        window_size: int = 10,
    ) -> dict[str, list[float]]:
        """璁＄畻鐔电殑鏃堕棿搴忓垪锛堟粦鍔ㄧ獥鍙ｏ級"""

        results = {}
        for agent_id in episode.agent_ids:
            actions = []
            for round_data in episode.rounds:
                for agent_action in round_data.actions:
                    if agent_action.agent_id == agent_id:
                        actions.append(agent_action.action.action_type)

            entropy_series = []
            for index in range(len(actions) - window_size + 1):
                window = actions[index : index + window_size]
                entropy_series.append(EntropyMetrics.calculate_entropy(window))

            results[agent_id] = entropy_series

        return results

    def detect_drift(
        self,
        episodes: list[Episode],
        agent_id: str,
        window_size: int = 5,
    ) -> DriftReport:
        """妫€娴?agent 鐨勮涓烘紓绉?"""

        if len(episodes) < 2:
            return DriftReport(agent_id=agent_id, episode_range=(0, 0))

        distributions = []
        for episode in episodes:
            actions = []
            for round_data in episode.rounds:
                for agent_action in round_data.actions:
                    if agent_action.agent_id == agent_id:
                        actions.append(agent_action.action.action_type)

            counter = Counter(actions)
            total = sum(counter.values())
            dist = {key: value / total for key, value in counter.items()}
            distributions.append(dist)

        jsd_values = []
        for index in range(len(distributions) - 1):
            jsd_values.append(EntropyMetrics.calculate_jsd(distributions[index], distributions[index + 1]))

        report = DriftReport(
            agent_id=agent_id,
            episode_range=(episodes[0].episode_id, episodes[-1].episode_id),
            jsd_values=jsd_values,
        )
        report.calculate_drift_level()
        return report

    def load_episode(self, episode_id: int) -> Optional[dict]:
        """浠庢棩蹇楀姞杞?episode 鏁版嵁"""
        filepath = self.logs_dir / f"episode_{episode_id:04d}.json"
        if not filepath.exists():
            return None

        return load_episode_artifact(filepath)
