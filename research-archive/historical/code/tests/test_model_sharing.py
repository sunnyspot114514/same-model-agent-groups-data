from run_batch_experiment import create_agents


def test_duplicate_model_paths_enable_shared_loading():
    model_config = {
        "phi": {"path": "phi.gguf", "n_ctx": 2048, "default_temperature": 0.7},
        "qwen": {"path": "qwen.gguf", "n_ctx": 2048, "default_temperature": 0.7},
    }
    agent_configs = [
        {"id": "agent_0", "model": "phi"},
        {"id": "agent_1", "model": "phi"},
        {"id": "agent_2", "model": "qwen"},
    ]

    agents = create_agents(model_config, agent_configs, n_threads=2)
    try:
        assert agents[0].share_model_across_agents is True
        assert agents[1].share_model_across_agents is True
        assert agents[2].share_model_across_agents is False
    finally:
        for agent in agents:
            agent.close()
