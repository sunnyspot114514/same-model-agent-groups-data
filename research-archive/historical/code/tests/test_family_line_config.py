from config import load_config


def test_family_line_models_and_experiments_are_registered():
    config = load_config()

    expected_models = {
        "qwen3-ollama": "qwen3:8b",
        "qwen35-9b": "qwen3.5:9b",
        "phi3": "phi3:3.8b",
        "phi4-ollama": "phi4-mini:latest",
    }
    for model_name, ollama_tag in expected_models.items():
        assert model_name in config["models"]
        assert config["models"][model_name]["backend"] == "ollama"
        assert config["models"][model_name]["ollama_model"] == ollama_tag

    expected_experiments = {
        "solo_qwen3_ollama",
        "solo_qwen3_ollama_exposed",
        "homo_qwen3_ollama",
        "solo_qwen35_9b",
        "solo_qwen35_9b_exposed",
        "homo_qwen35_9b",
        "solo_phi3",
        "solo_phi3_exposed",
        "homo_phi3",
        "solo_phi4_ollama",
        "solo_phi4_ollama_exposed",
        "homo_phi4_ollama",
    }
    assert expected_experiments.issubset(config["experiments"])
