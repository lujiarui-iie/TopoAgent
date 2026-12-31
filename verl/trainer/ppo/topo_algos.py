# Copyright 2025 TopoAgent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
TopoGRPO cognitive-grouping advantage estimation.
"""

from collections import defaultdict
from typing import Union

import numpy as np
import torch


def compute_functional_grouped_advantage(
    group1_scores: Union[np.ndarray, torch.Tensor],
    group2_scores: Union[np.ndarray, torch.Tensor],
    group1_mask: torch.Tensor,
    group2_mask: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    remove_std: bool = False,
) -> torch.Tensor:
    """
    Compute cognitive-grouped relative advantages for TopoGRPO.

    Separately normalizes turn-level rewards within homogeneous cognitive groups
    per prompt group (uid):
      - Group 1 (memory management): initial memory turn + memory subsequences of intermediate turns.
      - Group 2 (action selection): action subsequences of intermediate turns + terminal action turn.

    Args:
        group1_scores: Turn-level rewards for memory management group, shape (bs,).
        group2_scores: Turn-level rewards for action selection group, shape (bs,).
        group1_mask: Token-level mask for memory management tokens, shape (bs, response_length).
        group2_mask: Token-level mask for action selection tokens, shape (bs, response_length).
        response_mask: Valid response token mask, shape (bs, response_length).
        index: Prompt group UIDs, shape (bs,).
        epsilon: Small constant for numerical stability when dividing by standard deviation.
        remove_std: If True, subtract group mean without dividing by standard deviation.

    Returns:
        advantages: Token-level advantage tensor, shape (bs, response_length).
    """
    device = response_mask.device
    response_length = response_mask.shape[-1]
    bsz = response_mask.shape[0]

    def _to_tensor(x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device=device, dtype=torch.float32)
        return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)

    g1 = _to_tensor(group1_scores)
    g2 = _to_tensor(group2_scores)

    if g1.shape[0] != bsz or g2.shape[0] != bsz:
        raise ValueError(f"Group score shape mismatch: g1={g1.shape}, g2={g2.shape}, bsz={bsz}")

    g1_sample_active = group1_mask.sum(dim=-1) > 0
    g2_sample_active = group2_mask.sum(dim=-1) > 0

    group2score = defaultdict(list)
    group2mean = {}
    group2std = {}

    with torch.no_grad():
        for i in range(bsz):
            uid = index[i]
            if bool(g1_sample_active[i].item()):
                group2score[(uid, 0)].append(g1[i])
            if bool(g2_sample_active[i].item()):
                group2score[(uid, 1)].append(g2[i])

        for group_key, vals in group2score.items():
            if len(vals) == 1:
                group2mean[group_key] = vals[0]
                group2std[group_key] = torch.tensor(1.0, device=device)
            else:
                t = torch.stack(vals)
                group2mean[group_key] = torch.mean(t)
                group2std[group_key] = torch.std(t)

        g1_norm = torch.zeros_like(g1)
        g2_norm = torch.zeros_like(g2)

        for i in range(bsz):
            uid = index[i]

            if bool(g1_sample_active[i].item()):
                key = (uid, 0)
                if remove_std:
                    g1_norm[i] = g1[i] - group2mean[key]
                else:
                    g1_norm[i] = (g1[i] - group2mean[key]) / (group2std[key] + epsilon)

            if bool(g2_sample_active[i].item()):
                key = (uid, 1)
                if remove_std:
                    g2_norm[i] = g2[i] - group2mean[key]
                else:
                    g2_norm[i] = (g2[i] - group2mean[key]) / (group2std[key] + epsilon)

        advantages = (
            g1_norm.unsqueeze(-1).tile([1, response_length]) * group1_mask
            + g2_norm.unsqueeze(-1).tile([1, response_length]) * group2_mask
        )
        advantages = advantages * response_mask

    return advantages
