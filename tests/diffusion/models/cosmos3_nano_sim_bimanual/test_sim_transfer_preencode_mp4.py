# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import io
from fractions import Fraction
from typing import Any

import av
import pytest
import torch
from pytest_mock import MockerFixture
from test_sim_bimanual_preencode_mp4 import CODEC, api_server_mp4, guardrail_gate, sim_pipeline  # noqa: F401
from test_transfer_resolution_contract import pipeline as transfer_pipeline

from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual import (
    ARDiffusionRequestRejectedError,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def transfer_sim_pipeline() -> Any:
    pipe: Any = transfer_pipeline()
    doubles = vars(sim_pipeline(prefix=False, noise=True))
    own = ("manifest", "resolution_policy", "_initial_condition_latent")
    vars(pipe).update({name: value for name, value in doubles.items() if name not in own})
    pipe.manifest.digest = pipe.manifest.sampler_id = "cpu-fixture"
    pipe._encode_video_tensor = lambda video: torch.zeros(1, 3, (video.shape[2] - 1) // 4 + 1, 30, 52)
    return pipe


def transfer_request(
    frames: int,
    *,
    fps: Any = None,
    frame_rate: Any = None,
    output_type: str | None = None,
    source_fps: float | None = None,
    **extra: Any,
) -> DiffusionRequestBatch:
    params = OmniDiffusionSamplingParams(
        extra_args={
            "depth": {"control": torch.zeros(3, frames, 30, 52)},
            "guardrails": False,
            "video_codec_options": CODEC,
            **extra,
        },
        output_type=output_type,
        num_frames=frames,
        num_inference_steps=4,
        fps=fps,
        frame_rate=frame_rate,
    )
    prompt: Any = {"prompt": "test"}
    if source_fps is not None:
        prompt["additional_information"] = {"transfer_input_fps": source_fps}
    return DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="mp4")]
    )


@pytest.mark.parametrize(
    ("fps", "frame_rate", "rate"),
    [
        pytest.param(16.0, 30.0, 16.0, id="fps"),
        pytest.param(None, 30.0, 24.0, id="frame_rate_is_not_the_file_rate"),
        pytest.param(None, None, 24.0, id="neither"),
    ],
)
@pytest.mark.parametrize("frames", [1, 2, 4, 6, 7, 9])
def test_worker_mp4_holds_the_requested_frames_at_the_request_rate(
    frames: int, fps: float | None, frame_rate: float | None, rate: float
) -> None:
    rates: dict[str, Any] = {"fps": fps, "frame_rate": frame_rate, "source_fps": 25.0}
    reference = api_server_mp4(transfer_sim_pipeline(), transfer_request(frames, **rates), rate)
    pipe = transfer_sim_pipeline()
    result = pipe.forward(transfer_request(frames, preencode_mp4=True, **rates))
    (video,) = result.output["payload"]["video"]
    assert result.output["metadata"] == {"video": {"fps": rate, "frame_counts": [frames]}}
    assert video == reference
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        assert (stream.frames, stream.average_rate) == (frames, Fraction(rate))
    assert pipe._transformer_forward.call_args.kwargs["fps"] == 25.0
    assert result.media is None and pipe._states == {} and pipe._mp4_session is None


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"preencode_mp4": "true"}, "preencode_mp4 must be a boolean"),
        ({"output_type": "latent"}, "requires output_type='np'"),
        ({"preencode_batch_frames": 1}, "cannot be combined with preencode_batch_frames"),
    ],
)
def test_bad_request_is_rejected_before_any_session_change(
    mocker: MockerFixture, fields: dict[str, Any], match: str
) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    pipe = transfer_sim_pipeline()
    with pytest.raises(ARDiffusionRequestRejectedError, match=match):
        pipe.forward(transfer_request(6, **{"preencode_mp4": True, **fields}))
    assert pipe._states == {}
    pipe._denoise_chunk.assert_not_called()
    created.assert_not_called()


def test_guardrails_decide_between_frames_and_the_worker_mp4(mocker: MockerFixture) -> None:
    created = mocker.spy(ChunkedVideoMP4Session, "__init__")
    guarded = transfer_sim_pipeline().forward(transfer_request(6, preencode_mp4=True, guardrails=True))
    assert guarded.output["video"].shape[2] == 6
    created.assert_not_called()
    result = transfer_sim_pipeline().forward(transfer_request(6, preencode_mp4=True))
    (video,) = result.output["payload"]["video"]
    assert isinstance(video, bytes)
    created.assert_called_once()
