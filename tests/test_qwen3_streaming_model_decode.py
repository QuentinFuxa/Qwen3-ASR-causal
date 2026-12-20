"""KV-cached decode parity for the promoted WLK model (twin of experiments tests)."""

import pytest

torch = pytest.importorskip("torch")

from qwen3_asr_causal.model import (  # noqa: E402
    Qwen3ASRRealtimeQwenAudioSurgeryModel,
)
from qwen3_asr_causal.config import RealtimeAudioConfig  # noqa: E402

D_MODEL = 32
VOCAB = 16


class FakeCache:
    def __init__(self):
        self.running_sum = None
        self.count = 0

    def get_seq_length(self):
        return self.count


class _Out:
    def __init__(self, last_hidden_state, past_key_values=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values


class FakeCachingQwenTextModel(torch.nn.Module):
    def __init__(self, vocab_size: int = VOCAB, hidden_size: int = D_MODEL):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList()
        self.norm = torch.nn.Identity()
        self.forwarded_positions = 0

    def forward(self, inputs_embeds, past_key_values=None, use_cache=False, **_kwargs):
        self.forwarded_positions += int(inputs_embeds.shape[1])
        if past_key_values is None:
            cache = FakeCache() if use_cache else None
            running = torch.zeros(
                inputs_embeds.shape[0], inputs_embeds.shape[2],
                dtype=inputs_embeds.dtype, device=inputs_embeds.device,
            )
            count = 0
        else:
            cache = past_key_values
            running = cache.running_sum.clone()
            count = cache.count
        hidden = []
        for t in range(inputs_embeds.shape[1]):
            running = running + inputs_embeds[:, t, :]
            count += 1
            hidden.append(running / count)
        out = torch.stack(hidden, dim=1)
        if cache is not None:
            cache.running_sum = running
            cache.count = count
        return _Out(out, past_key_values=cache if use_cache else None)


class FakeAudioTower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(128, D_MODEL, bias=False)

    def _get_feat_extract_output_lengths(self, lengths):
        return lengths // 8


def make_model(text_model=None):
    torch.manual_seed(0)
    return Qwen3ASRRealtimeQwenAudioSurgeryModel(
        RealtimeAudioConfig(d_model=D_MODEL),
        qwen_model_id="fake",
        audio_tower=FakeAudioTower(),
        text_model=text_model if text_model is not None else FakeCachingQwenTextModel(),
        lm_head=torch.nn.Linear(D_MODEL, VOCAB, bias=False),
        bos_token_id=1,
        wait_token_id=0,
    ).eval()


def test_cached_matches_uncached_with_controls():
    model = make_model()
    torch.manual_seed(2)
    frame_hidden = torch.randn(2, 5, D_MODEL)
    kwargs = dict(
        max_new_tokens=10,
        eos_token_id=5,
        suppress_token_ids=[2],
        repetition_penalty=1.2,
        no_repeat_ngram_size=2,
    )
    a = model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=False, **kwargs
    )
    b = model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=True, **kwargs
    )
    assert torch.equal(a, b)


def test_cached_matches_uncached_with_prefix():
    model = make_model()
    torch.manual_seed(3)
    frame_hidden = torch.randn(1, 3, D_MODEL)
    kwargs = dict(
        prefix_token_ids=[10, 7, 7, 7, 11],
        audio_placeholder_token_id=7,
        max_new_tokens=6,
        eos_token_id=5,
    )
    a = model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=False, **kwargs
    )
    b = model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=True, **kwargs
    )
    assert torch.equal(a, b)


def test_cached_path_is_cheaper():
    model = make_model()
    torch.manual_seed(4)
    frame_hidden = torch.randn(1, 24, D_MODEL)
    model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=False, max_new_tokens=12
    )
    uncached = model.text_model.forwarded_positions
    model.text_model.forwarded_positions = 0
    model.generate_full_hypothesis_from_cached_audio(
        frame_hidden, use_decoder_kv_cache=True, max_new_tokens=12
    )
    cached = model.text_model.forwarded_positions
    assert cached == 24 + 1 + 11
    assert cached < uncached / 4


def make_qwen_decoder_model():
    """Wrapper around a small, randomly initialised real Qwen3-ASR decoder."""
    pytest.importorskip("qwen_asr")
    from qwen3_asr_causal.model import _register_qwen3_asr_transformers

    _register_qwen3_asr_transformers()
    from qwen_asr.core.transformers_backend.configuration_qwen3_asr import (
        Qwen3ASRTextConfig,
    )
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
        Qwen3ASRThinkerTextModel,
    )

    torch.manual_seed(0)
    text_model = Qwen3ASRThinkerTextModel(
        Qwen3ASRTextConfig(
            vocab_size=VOCAB,
            hidden_size=D_MODEL,
            intermediate_size=2 * D_MODEL,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
            initializer_range=0.3,
        )
    )
    return make_model(text_model)


def test_cached_suffix_forward_matches_one_full_forward():
    """A multi-token block appended to a KV cache must see the cached steps
    and stay causal inside the block."""
    model = make_qwen_decoder_model()
    torch.manual_seed(3)
    embeds = torch.randn(1, 40, D_MODEL)
    with torch.no_grad():
        full = model._forward_text_model(embeds, use_cache=False).last_hidden_state
        prefix = model._forward_text_model(embeds[:, :25])
        suffix = model._forward_text_model(
            embeds[:, 25:], past_key_values=prefix.past_key_values
        )
    split = torch.cat([prefix.last_hidden_state, suffix.last_hidden_state], dim=1)
    torch.testing.assert_close(split, full, atol=1e-5, rtol=0)


def _accelerators():
    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devices.append("mps")
    return devices or [pytest.param("none", marks=pytest.mark.skip("no accelerator"))]


@pytest.mark.parametrize("device", _accelerators())
def test_half_precision_prefix_forward_matches_cpu_float32(device):
    """The cached prefix forward is the path serving uses in float16. On MPS
    (macOS 27) the attention kernel that builds its own causal mask returns
    wrong values there, which produced one repeated token per hypothesis."""
    model = make_qwen_decoder_model()
    torch.manual_seed(4)
    embeds = torch.randn(1, 48, D_MODEL)
    with torch.no_grad():
        reference = model._forward_text_model(embeds).last_hidden_state
        half = model.to(device, torch.float16)
        hidden = half._forward_text_model(
            embeds.to(device, torch.float16)
        ).last_hidden_state
    torch.testing.assert_close(hidden.float().cpu(), reference, atol=0.05, rtol=0)
