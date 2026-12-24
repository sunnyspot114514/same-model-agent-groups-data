import json

from runtime.batch_progress import get_pending_episode_ids, save_batch_summary


def test_batch_progress_handles_gaps_and_merges_results(tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    for episode_id in (0, 2):
        (log_dir / f"episode_{episode_id:04d}.json").write_text("{}", encoding="utf-8")

    assert get_pending_episode_ids(log_dir, 4) == [1, 3]

    (log_dir / "batch_summary.json").write_text(
        json.dumps(
            {
                "experiment": "exp",
                "results": [
                    {"episode_id": 0, "duration_sec": 1.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    save_batch_summary(
        log_dir,
        "exp",
        new_results=[{"episode_id": 2, "duration_sec": 2.0}],
        requested_episodes=4,
    )

    summary = json.loads((log_dir / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary["episodes_completed"] == 2
    assert [result["episode_id"] for result in summary["results"]] == [0, 2]
