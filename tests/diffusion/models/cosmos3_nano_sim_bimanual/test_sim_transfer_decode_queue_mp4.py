# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch
from test_sim_bimanual_preencode_mp4 import api_server_mp4, guardrail_gate  # noqa: F401
from test_sim_transfer_preencode_mp4 import transfer_request, transfer_sim_pipeline

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.utils.media_utils import count_mp4_frames

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.mark.parametrize("frames", [4, 6, 9])
def test_transfer_rollout_through_the_queue_gives_the_host_route_bytes(frames: int) -> None:
    files: list[bytes] = []
    for flag in (False, True):
        pipe = transfer_sim_pipeline()
        pipe.device = torch.device("cuda")
        request = transfer_request(frames, fps=30.0, preencode_mp4=flag)
        if flag:
            result = pipe.forward(request)
            assert result.output["metadata"] == {"video": {"fps": 30.0, "frame_counts": [frames]}}
            files.extend(result.output["payload"]["video"])
        else:
            files.append(api_server_mp4(pipe, request, 30.0))
        assert pipe._vae_decode_stream is not None
    assert files[0] == files[1] and count_mp4_frames(files[1]) == frames
