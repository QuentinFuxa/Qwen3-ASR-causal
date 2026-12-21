"""Loading of the original Qwen3-ASR checkpoints on native Transformers."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import Qwen3ASRForConditionalGeneration  # noqa: E402

from qwen3_asr_causal.hf_model import (  # noqa: E402
    _ORIGINAL_KEY_MAPPING,
    QwenAudioTower,
    load_qwen3_asr_config,
    load_qwen3_asr_model,
)

THINKER_CONFIG = {
    "model_type": "qwen3_asr",
    "thinker_config": {
        "audio_token_id": 5,
        "audio_config": {
            "d_model": 16,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 32,
            "encoder_layers": 2,
            "downsample_hidden_size": 8,
            "num_mel_bins": 128,
            "output_dim": 24,
            "n_window": 50,
            "n_window_infer": 800,
            "activation_function": "gelu",
        },
        "text_config": {
            "hidden_size": 24,
            "intermediate_size": 48,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 12,
            "vocab_size": 32,
            "rope_theta": 1000000,
            "rope_scaling": {"mrope_section": [2, 2, 2], "interleaved": True},
            "tie_word_embeddings": False,
        },
    },
}


@pytest.fixture
def checkpoint(tmp_path):
    """A tiny checkpoint in the original ``thinker.`` layout, and its model."""
    (tmp_path / "config.json").write_text(json.dumps(THINKER_CONFIG))
    torch.manual_seed(0)
    model = Qwen3ASRForConditionalGeneration(load_qwen3_asr_config(str(tmp_path)))
    prefixes = {
        native: pattern.removeprefix("^").replace("\\", "")
        for pattern, native in _ORIGINAL_KEY_MAPPING.items()
    }
    state = {}
    for name, tensor in model.state_dict().items():
        native = next(prefix for prefix in prefixes if name.startswith(prefix))
        state[prefixes[native] + name.removeprefix(native)] = tensor.clone()
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    return tmp_path, model.eval()


def test_original_layout_loads_every_weight(checkpoint):
    path, expected = checkpoint
    names = set(load_file(path / "model.safetensors"))
    assert {"thinker.audio_tower.proj1.weight", "thinker.lm_head.weight"} <= names

    loaded = load_qwen3_asr_model(str(path), dtype=torch.float32).state_dict()

    assert loaded.keys() == expected.state_dict().keys()
    for name, tensor in expected.state_dict().items():
        assert torch.equal(loaded[name], tensor), name


def test_incomplete_checkpoint_is_refused(checkpoint):
    """Transformers only warns, then transcribes with random weights."""
    path, _ = checkpoint
    state = load_file(path / "model.safetensors")
    del state["thinker.audio_tower.proj1.weight"]
    save_file(state, path / "model.safetensors", metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match="did not load cleanly"):
        load_qwen3_asr_model(str(path))


def test_other_model_types_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    with pytest.raises(ValueError, match="not a Qwen3-ASR checkpoint"):
        load_qwen3_asr_config(str(tmp_path))


def test_tower_attends_over_the_whole_window(checkpoint):
    """The native encoder isolates 8 s windows; the windowed backend must not."""
    _, model = checkpoint
    tower = QwenAudioTower(model)
    torch.manual_seed(1)
    mel = torch.randn(128, 1000)
    changed = mel.clone()
    changed[:, 900:] += 1.0
    with torch.no_grad():
        first, second = (tower(m, torch.tensor([1000])) for m in (mel, changed))
    assert first.shape == (130, 24)
    # Convolutions stop at each 1 s chunk, so only attention can carry this back.
    assert not torch.equal(first[:50], second[:50])


@pytest.mark.parametrize("frames, steps", [(37, 5), (100, 13), (192, 25), (250, 33)])
def test_tower_does_not_pad_short_windows(checkpoint, frames, steps):
    _, model = checkpoint
    tower = QwenAudioTower(model)
    with torch.no_grad():
        out = tower(torch.randn(128, frames), torch.tensor([frames]))
    assert out.shape == (steps, 24)
