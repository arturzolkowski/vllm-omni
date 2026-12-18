# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare windowed K/V storage with the original joins through real transformer layers."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual as pipeline_module
import vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.transformer_cosmos3_nano_sim_bimanual as transformer_module
from tests.diffusion.models.cosmos3_nano_sim_bimanual.test_batched_clean_commit import (
    HEAD,
    LAYERS,
    WIDTH,
    DenseAttention,
    layers,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual import (
    Cosmos3NanoSimBimanualPipeline,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.state_cosmos3_nano_sim_bimanual import (
    Cosmos3NanoSimBimanualSessionState,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

CHANNELS, GRID_H, GRID_W, ACTIONS = 4, 2, 3, 2
TOKENS = ACTIONS + GRID_H * GRID_W
PASSES = 4
TEXT_LENGTHS = (256, 257, 4)


class SameLengthAttention(DenseAttention):
    """The plain attention kernel, with a check that keys and values cover the same tokens."""

    def forward(self, q, k, v):
        assert k.shape[1] == v.shape[1]
        return super().forward(q, k, v)


class ConstructorStopError(Exception):
    """Ends the pipeline constructor once it has read the deployment options."""


def small_transformer(dtype=torch.float32):
    """The real forward of the Sim-Bimanual transformer over small layers."""
    torch.manual_seed(7)
    net = layers(torch.device("cpu"), dtype)
    for layer in net:
        layer.cross_attention.attn = SameLengthAttention()
    proj_in, proj_out = nn.Linear(CHANNELS, WIDTH).to(dtype), nn.Linear(WIDTH, CHANNELS).to(dtype)
    time_embedder, action_proj = nn.Linear(1, WIDTH).to(dtype), nn.Linear(3, WIDTH).to(dtype)

    def rope(hidden, *, frame_start, num_frames, **_):
        positions = torch.arange(frame_start * TOKENS, (frame_start + num_frames) * TOKENS).float()
        phases = positions.view(1, -1, 1, 1) * torch.arange(1, HEAD + 1).view(1, 1, 1, -1) * 0.001
        return phases.cos().to(dtype), phases.sin().to(dtype)

    model = SimpleNamespace(
        _inductor_cudagraphs=False,
        num_hidden_layers=len(net),
        hidden_size=WIDTH,
        timestep_scale=1000.0,
        gen_layers=net,
        manifest=SimpleNamespace(sink_frames=0, window_frames=None),
        _pad_to_patch_size=lambda h, w: (h, w, 0, 0),
        patchify=lambda x, frames, h, w: x.permute(0, 2, 3, 4, 1).reshape(1, frames * h * w, CHANNELS),
        unpatchify=lambda x, frames, h, w: x.reshape(1, frames, h, w, CHANNELS).permute(0, 4, 1, 2, 3),
        proj_in=proj_in,
        proj_out=proj_out,
        time_embedder=lambda t: time_embedder(t.view(1, 1).to(dtype)),
        _prepare_conditioning_tokens=lambda hidden, *, num_frames, action_latents, action_domain_ids: action_proj(
            action_latents
        ).view(1, num_frames, ACTIONS, WIDTH),
        _current_rope=rope,
        _offload_context=lambda name: nullcontext(),
        norm_moe_gen=nn.RMSNorm(WIDTH, eps=1e-6).to(dtype),
    )
    return partial(transformer_module.Cosmos3NanoSimBimanualTransformer.forward, model)


@torch.no_grad()
def rollout(
    transformer, *, switch, window, sink, chunk, batched, text_lengths, chunks, dtype=torch.float32, release=False
):
    """Requests on one pipeline: first frame, then chunks of PASSES denoise passes and a clean commit.

    The clean commit is one pass over the chunk when ``batched``, else one per frame.

    One chunk in the middle is short, which changes how the history lines up
    with the window. Later the same session prepares a second time, as its
    next tick does, and must keep the history. With ``release`` the storage is
    released just before that, as a pool change does. Like the real method,
    the double of ``release_captured_graphs`` also drops the storage.
    """
    released = []
    pipe = SimpleNamespace(
        manifest=SimpleNamespace(
            window_frames=window, sink_frames=sink, chunk_size=chunk, conditioning_tokens_per_frame=ACTIONS
        ),
        _SESSION_CAPACITY=1,
        _MAIN_BRANCH="main",
        transformer=transformer,
        kv_window_buffer=switch,
    )

    def release_captured_graphs():
        released.append(1)
        pipe._dense_attention_cache = None

    pipe.release_captured_graphs = release_captured_graphs
    pipe._append_dense_kv = partial(Cosmos3NanoSimBimanualPipeline._append_dense_kv, pipe)
    geometry = SimpleNamespace(
        latent_height=GRID_H, latent_width=GRID_W, patch_grid=(GRID_H, GRID_W), tokens_per_frame=lambda _: TOKENS
    )
    generator, actions = torch.Generator().manual_seed(11), torch.Generator().manual_seed(13)
    videos: list[torch.Tensor] = []
    histories: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    for request, text_length in enumerate(text_lengths):
        text = [
            tuple(torch.randn(1, text_length + 2, 2, HEAD, generator=generator).to(dtype) for _ in range(2))
            for _ in range(LAYERS)
        ]
        addresses: set[int] = set()
        state = Cosmos3NanoSimBimanualSessionState(f"request-{request}")
        target = 1 + chunks * chunk
        Cosmos3NanoSimBimanualPipeline._prepare_dense_attention(pipe, state, text, text_length, geometry, target)
        assert (state.dense_attention is not None) == switch

        def forward(latent, timestep, frame_start, *, clean, commit, causal=False):
            frames = latent.shape[2]
            output = Cosmos3NanoSimBimanualPipeline._transformer_forward(
                pipe,
                state,
                latent,
                torch.full((1,), timestep),
                geometry=geometry,
                text_kv=text,
                real_text_kv_len=text_length,
                frame_start=frame_start,
                fps=15.0,
                action_latents=torch.randn(1, frames * ACTIONS, 3, generator=actions).to(dtype),
                action_domain_ids=None,
                condition_vision=clean,
                null_action_frame_indexes=tuple(i for i in range(frames) if (frame_start + i) % 3 == 0),
                commit_current=commit,
                frame_causal=causal,
            )
            videos.append(output.video)
            if commit:
                histories.append([(k.clone(), v.clone()) for k, v in state.dense_kv_by_branch["main"]])
                if switch:
                    addresses.update(buffer.data_ptr() for pair in state.dense_attention.kv for buffer in pair)
            return output.video

        first = torch.randn(1, CHANNELS, 1, GRID_H, GRID_W, generator=generator).to(dtype)
        forward(first, 0.0, 0, clean=True, commit=True)
        frame = 1
        for index in range(chunks):
            frames = 1 if index == 2 else chunk
            latent = torch.randn(1, CHANNELS, frames, GRID_H, GRID_W, generator=generator).to(dtype)
            for step in range(PASSES):
                latent = latent - 0.25 * forward(latent, 1.0 - 0.25 * step, frame, clean=False, commit=False)
            if batched:
                forward(latent, 0.0, frame, clean=True, commit=True, causal=True)
            else:
                for local in range(frames):
                    forward(latent[:, :, local : local + 1], 0.0, frame + local, clean=True, commit=True)
            frame += frames
            if index == 4:
                if release:
                    pipe.release_captured_graphs()
                Cosmos3NanoSimBimanualPipeline._prepare_dense_attention(
                    pipe, state, text, text_length, geometry, target
                )
                if switch and release:
                    for views, buffers in zip(state.dense_kv_by_branch["main"], state.dense_attention.kv):
                        for view, buffer in zip(views, buffers):
                            assert view.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr()
        assert histories[-1][0][0].shape[1] == min(frame, sink + window) * TOKENS
        if switch and not release:
            assert len(addresses) == 2 * LAYERS
    return videos, histories, len(released)


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("window,sink,chunk", [(5, 2, 2), (4, 2, 2), (3, 0, 2), (1, 2, 3), (1, 4, 6)])
def test_window_buffer_matches_join_path_bit_for_bit(monkeypatch, window, sink, chunk, batched):
    compare_with_join_path(monkeypatch, window, sink, chunk, batched)


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("window,sink,chunk", [(5, 2, 2), (1, 2, 3)])
def test_window_buffer_matches_join_path_in_bfloat16_with_a_storage_release(monkeypatch, window, sink, chunk, batched):
    compare_with_join_path(monkeypatch, window, sink, chunk, batched, dtype=torch.bfloat16, release=True)


def buffer_joins(window, sink, chunk, chunks):
    """K and V joins of one batched request with the buffer: one per layer for each clean frame past the window."""
    retained, frames_past_window = 1, 0
    for index in range(chunks):
        frames = 1 if index == 2 else chunk
        frames_past_window += sum(retained + local > sink + window for local in range(frames))
        retained = min(retained + frames, sink + window)
    return 2 * LAYERS * frames_past_window


def compare_with_join_path(monkeypatch, window, sink, chunk, batched, dtype=torch.float32, release=False):
    """Compare all outputs and commits as the window slides and the prompt outgrows the buffer."""
    joins = []
    original = transformer_module._dense_clean_kv

    def counted(*args):
        joins.append(1)
        return original(*args)

    monkeypatch.setattr(transformer_module, "_dense_clean_kv", counted)
    transformer = small_transformer(dtype)
    settings = dict(window=window, sink=sink, chunk=chunk, batched=batched, text_lengths=TEXT_LENGTHS, chunks=7)
    settings.update(dtype=dtype, release=release)
    off_videos, off_histories, off_released = rollout(transformer, switch=False, **settings)
    off_joins = len(joins)
    joins.clear()
    on_videos, on_histories, on_released = rollout(transformer, switch=True, **settings)

    assert len(on_videos) == len(off_videos) and len(on_histories) == len(off_histories)
    assert all(torch.equal(on, off) for on, off in zip(on_videos, off_videos, strict=True))
    for on, off in zip(on_histories, off_histories, strict=True):
        assert len(on) == len(off) == LAYERS
        assert all(torch.equal(a, b) for pair_on, pair_off in zip(on, off) for a, b in zip(pair_on, pair_off))
    asked = len(TEXT_LENGTHS) if release else 0
    assert (off_released, on_released) == (asked, asked + 1)
    if batched:
        assert 0 < len(joins) == len(TEXT_LENGTHS) * buffer_joins(window, sink, chunk, 7) < off_joins
    else:
        assert len(joins) == off_joins == 0


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("window", [3, None])
def test_window_buffer_switch_selects_storage(switch, window):
    """Under a window the key selects the storage: a text room of 256 tokens, the window and one chunk.

    Full history keeps its storage for the requested rollout with the key off and on.
    """
    pipe = SimpleNamespace(
        manifest=SimpleNamespace(window_frames=window, sink_frames=2, chunk_size=4, conditioning_tokens_per_frame=4),
        _SESSION_CAPACITY=1,
        _MAIN_BRANCH="main",
        kv_window_buffer=switch,
    )
    state = Cosmos3NanoSimBimanualSessionState("test")
    text = [(torch.ones(1, 3, 2, 8), torch.ones(1, 3, 2, 8))]
    geometry = SimpleNamespace(tokens_per_frame=lambda _: 10)
    Cosmos3NanoSimBimanualPipeline._prepare_dense_attention(pipe, state, text, 3, geometry, 100)
    assert (state.dense_attention is not None) == (switch or window is None)
    if window is None:
        assert state.dense_attention.kv[0][0].shape == (1, 3 + 100 * 10, 2, 8)
        assert state.dense_attention.window_tokens is None
    elif switch:
        assert state.dense_attention.kv[0][0].shape == (1, 256 + (2 + 3 + 4) * 10, 2, 8)
        assert state.dense_attention.window_tokens == (20, 30)


@pytest.mark.parametrize(
    "model_config,expected",
    [
        ({}, False),
        ({"kv_window_buffer": False}, False),
        ({"kv_window_buffer": True}, True),
        ({"kv_window_buffer": "false"}, None),
    ],
)
def test_window_buffer_key_is_read_by_the_constructor(monkeypatch, model_config, expected):
    """Stop after reading deployment options, before loading model weights."""

    def stop(*_):
        raise ConstructorStopError

    assert Cosmos3NanoSimBimanualPipeline.kv_window_buffer is False
    monkeypatch.setattr(pipeline_module, "resolve_ar_compile_mode", lambda config: None)
    monkeypatch.setattr(pipeline_module, "validate_sim_parallel_config", lambda config: None)
    monkeypatch.setattr(pipeline_module.Cosmos3OmniDiffusersPipeline, "__init__", lambda self, **_: None)
    monkeypatch.setattr(pipeline_module.Cosmos3NanoSimBimanualManifest, "from_od_config", lambda config: None)
    monkeypatch.setattr(Cosmos3NanoSimBimanualPipeline, "_build_resolution_policy", staticmethod(stop))
    pipe = Cosmos3NanoSimBimanualPipeline.__new__(Cosmos3NanoSimBimanualPipeline)
    if expected is None:
        with pytest.raises(ValueError, match="kv_window_buffer must be a boolean"):
            pipe.__init__(od_config=SimpleNamespace(model_config=model_config))
        return
    with pytest.raises(ConstructorStopError):
        pipe.__init__(od_config=SimpleNamespace(model_config=model_config))
    assert pipe.kv_window_buffer is expected
