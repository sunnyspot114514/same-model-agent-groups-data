from config import load_config
from run_batch_experiment import create_agents


STRICT_EXPERIMENTS = {
    f"strict_{backend}_{visibility}_{norm}"
    for backend in ("lcpp", "ollama")
    for visibility in ("full", "blind", "aggregate")
    for norm in ("free", "norm")
} | {
    f"strict_{backend}_solo_{norm}"
    for backend in ("lcpp", "ollama")
    for norm in ("free", "norm")
}


def test_strict_matched_matrix_is_complete():
    config = load_config()

    assert STRICT_EXPERIMENTS.issubset(config["experiments"])
    for experiment_name in STRICT_EXPERIMENTS:
        experiment = config["experiments"][experiment_name]
        assert experiment["rounds"] == 30
        for agent in experiment["agents"]:
            assert agent.get("temperature", 0.7) == 0.7


def test_strict_backends_share_paths_and_sampling_settings():
    config = load_config()
    models = config["models"]

    for family in ("phi4", "qwen3", "deepseek"):
        lcpp = models[f"strict-{family}-lcpp"]
        ollama = models[f"strict-{family}-ollama"]
        assert lcpp["path"] == ollama["path"]
        assert lcpp["backend"] == "llama_cpp"
        assert ollama["backend"] == "ollama"
        for key in (
            "default_temperature",
            "n_ctx",
            "top_k",
            "top_p",
            "min_p",
            "repeat_penalty",
            "repeat_last_n",
            "max_tokens",
        ):
            assert lcpp[key] == ollama[key]


def test_sampling_settings_reach_agent_instances():
    config = load_config()
    experiment = config["experiments"]["strict_ollama_full_free"]
    agents = create_agents(
        config["models"],
        experiment["agents"],
        n_threads=2,
        inference_config=config["runtime"],
    )
    try:
        assert {agent.backend for agent in agents} == {"ollama"}
        assert {agent.temperature for agent in agents} == {0.7}
        assert {agent.top_k for agent in agents} == {40}
        assert {agent.top_p for agent in agents} == {0.9}
        assert {agent.min_p for agent in agents} == {0.0}
        assert {agent.repeat_penalty for agent in agents} == {1.1}
        assert {agent.repeat_last_n for agent in agents} == {64}
        assert {agent.max_tokens for agent in agents} == {256}
    finally:
        for agent in agents:
            agent.close()
