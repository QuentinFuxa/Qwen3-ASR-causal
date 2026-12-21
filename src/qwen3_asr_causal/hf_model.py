"""Load Qwen3-ASR checkpoints on the native Transformers 5 implementation.

Transformers ships ``qwen3_asr`` since 5.13, but only reads the converted
``Qwen/Qwen3-ASR-*-hf`` layout. The original ``Qwen/Qwen3-ASR-*`` repositories
nest everything under ``thinker`` and use the same ``model_type``, so
``from_pretrained`` accepts them, ignores their config and returns a randomly
initialised model with a warning only. The helpers below translate the config
and the weight names, and refuse to return a partially loaded model.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import (
    PreTrainedConfig,
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    WhisperFeatureExtractor,
)
from transformers.models.qwen3_asr.modeling_qwen3_asr import SinusoidsPositionEmbedding

_AUDIO_CONFIG_KEYS = (
    "activation_dropout",
    "activation_function",
    "attention_dropout",
    "d_model",
    "downsample_hidden_size",
    "dropout",
    "encoder_attention_heads",
    "encoder_ffn_dim",
    "encoder_layers",
    "initializer_range",
    "n_window",
    "n_window_infer",
    "num_mel_bins",
    "output_dim",
    "scale_embedding",
)
_TEXT_CONFIG_KEYS = (
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "max_position_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "rms_norm_eps",
    "tie_word_embeddings",
    "use_cache",
    "vocab_size",
)
_ORIGINAL_KEY_MAPPING = {
    r"^thinker\.audio_tower\.proj1\.": "model.multi_modal_projector.linear_1.",
    r"^thinker\.audio_tower\.proj2\.": "model.multi_modal_projector.linear_2.",
    r"^thinker\.audio_tower\.": "model.audio_tower.",
    r"^thinker\.model\.": "model.language_model.",
    r"^thinker\.lm_head\.": "lm_head.",
}
# Positional table of the original tower. The native one stops at 13 steps, the
# length of one convolution chunk, but the causal encoder indexes past it.
_MAX_SOURCE_POSITIONS = 1500


def _config_from_thinker(raw: dict[str, Any]) -> Qwen3ASRConfig:
    thinker = raw["thinker_config"]
    audio, text = thinker["audio_config"], thinker["text_config"]
    # The decoder's M-RoPE sections all receive the same positions for speech,
    # which makes it plain RoPE: only theta matters.
    return Qwen3ASRConfig(
        audio_config={
            "model_type": "qwen3_asr_encoder",
            **{key: audio[key] for key in _AUDIO_CONFIG_KEYS if key in audio},
        },
        text_config={
            "model_type": "qwen3",
            **{key: text[key] for key in _TEXT_CONFIG_KEYS if key in text},
            "rope_parameters": {"rope_type": "default", "rope_theta": text["rope_theta"]},
        },
        audio_token_id=thinker["audio_token_id"],
        tie_word_embeddings=text["tie_word_embeddings"],
    )


def load_qwen3_asr_config(model_id: str) -> Qwen3ASRConfig:
    """Config of an original or ``-hf`` Qwen3-ASR checkpoint."""
    raw, _ = PreTrainedConfig.get_config_dict(model_id)
    if raw.get("model_type") != "qwen3_asr":
        raise ValueError(f"{model_id!r} is not a Qwen3-ASR checkpoint (model_type={raw.get('model_type')!r})")
    if "thinker_config" in raw:
        return _config_from_thinker(raw)
    return Qwen3ASRConfig.from_pretrained(model_id)


def load_qwen3_asr_model(model_id: str, **load_kwargs: Any) -> Qwen3ASRForConditionalGeneration:
    """Weights of an original or ``-hf`` Qwen3-ASR checkpoint."""
    raw, _ = PreTrainedConfig.get_config_dict(model_id)
    if "thinker_config" in raw:
        load_kwargs["key_mapping"] = _ORIGINAL_KEY_MAPPING
    model, info = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_id,
        config=load_qwen3_asr_config(model_id),
        output_loading_info=True,
        **load_kwargs,
    )
    problems = {
        name: sorted(map(str, info[name]))[:4]
        for name in ("missing_keys", "unexpected_keys", "mismatched_keys")
        if info.get(name)
    }
    if problems:
        raise RuntimeError(f"Qwen3-ASR checkpoint {model_id!r} did not load cleanly: {problems}")
    return model


def load_mel_feature_extractor(model_id: str) -> WhisperFeatureExtractor:
    """Plain Whisper mels: the native Qwen extractor pads to whole seconds,
    which would add silence frames to every streamed chunk."""
    return WhisperFeatureExtractor.from_pretrained(model_id)


class QwenAudioTower(nn.Module):
    """Native audio encoder and projector, laid out like the original tower.

    Keeps the parameter names (``proj1``/``proj2`` included) that the published
    causal tower checkpoints use.
    """

    def __init__(self, model: Qwen3ASRForConditionalGeneration) -> None:
        super().__init__()
        encoder = model.model.audio_tower
        projector = model.model.multi_modal_projector
        self.chunk_frames = 2 * int(encoder.config.n_window)
        self.conv2d1 = encoder.conv2d1
        self.conv2d2 = encoder.conv2d2
        self.conv2d3 = encoder.conv2d3
        self.conv_out = encoder.conv_out
        self.positional_embedding = SinusoidsPositionEmbedding(
            _MAX_SOURCE_POSITIONS, encoder.config.d_model
        ).to(device=encoder.conv_out.weight.device)
        self.layers = encoder.layers
        self.ln_post = encoder.ln_post
        self.proj1 = projector.linear_1
        self.act = projector.act
        self.proj2 = projector.linear_2

    def forward(self, input_features: torch.Tensor, feature_lens: torch.Tensor) -> torch.Tensor:
        """Encode one ``[n_mels, frames]`` window into ``[steps, output_dim]``.

        Not the native encoder's forward: that one splits attention every 8 s
        and pads windows shorter than a second. The windowed backend was
        validated with attention over its whole window and unpadded short ones.
        """
        frames = int(feature_lens.reshape(-1)[0])
        chunks = input_features[:, :frames].T.split(self.chunk_frames)
        x = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
        for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
            x = F.gelu(conv(x))
        x = self.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        x = x + self.positional_embedding(x.shape[1]).to(x.dtype)
        # Only the last chunk can be padded; each convolution halves its length.
        last_steps = -(-chunks[-1].shape[0] // 8)
        hidden = x.flatten(0, 1)[: (len(chunks) - 1) * x.shape[1] + last_steps]
        whole_window = torch.tensor([0, hidden.shape[0]], device=hidden.device)
        for layer in self.layers:
            hidden = layer(hidden, whole_window)[0]
        return self.proj2(self.act(self.proj1(self.ln_post(hidden))))
