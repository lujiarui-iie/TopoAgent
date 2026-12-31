# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import re
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type, Tuple

import numpy as np
import ray
import torch
import random
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager
from gigpo import core_gigpo
from verl.trainer.ppo import topo_algos

from agent_system.multi_turn_rollout import InteractiveTrajectoryCollector, adjust_batch
from agent_system.multi_turn_rollout.credit_allocator import (
    CreditAllocator,
    compute_trajectory_credit_scores,
)

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GiGPO = 'gigpo'
    FUNCTIONAL_GROUPED = 'functional_grouped'  # Functional grouped advantage (operation vs decision)


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def functional_apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float) -> Tuple[DataProto, Dict]:
    """Rewrite ALFWorld rewards using functional-group1 style per-turn scores without trajectory-level propagation."""
    reward_tensor = data.batch['token_level_scores']
    device = reward_tensor.device

    def _to_numpy_float(x, default=None):
        if x is None:
            return default
        if isinstance(x, torch.Tensor):
            return x.detach().long().cpu().numpy()
        return np.asarray(x, dtype=np.float32)

    f1_list = data.non_tensor_batch.get('is_format_valid', None)
    action_list = data.non_tensor_batch.get('is_action_valid', None)
    f2_list = data.non_tensor_batch.get('is_format_valid_2', None)
    sop_list = data.non_tensor_batch.get('is_operation_valid_static', None)
    dop_list = data.non_tensor_batch.get('is_operation_valid_dynamic', None)
    op_list = data.non_tensor_batch.get('is_operation_valid', None)
    turn_nos = data.non_tensor_batch.get('turn_no', None)

    if f1_list is None or action_list is None or f2_list is None:
        metrics = {
            'episode/score': 0.0,
            'episode/won_rate': 0.0,
            'episode/action_valid': 0.0,

        }
        return data, metrics

    if op_list is None:
        op_list = np.ones(len(data), dtype=np.float32)
    if sop_list is None:
        sop_list = op_list
    if dop_list is None:
        dop_list = op_list

    f1_arr = _to_numpy_float(f1_list)
    action_arr = _to_numpy_float(action_list)
    f2_arr = _to_numpy_float(f2_list)
    sop_arr = _to_numpy_float(sop_list)
    dop_arr = _to_numpy_float(dop_list)
    op_arr = _to_numpy_float(op_list)

    attention_mask = data.batch['attention_mask']
    prompt_length = data.batch['prompts'].shape[-1]
    valid_response_length = attention_mask[:, prompt_length:].sum(dim=-1).long().clamp(min=1)
    row_indices = torch.arange(len(data), device=device)
    won_scores = reward_tensor[row_indices, valid_response_length - 1].detach().float().cpu().numpy()

    # response_mask = data.batch['response_mask']
    # valid_response_length = response_mask.sum(dim=-1).long().clamp(min=1)
    # row_indices = torch.arange(len(data), device=device)
    # won_raw_scores = reward_tensor[row_indices, valid_response_length - 1].detach().long().cpu().numpy()
    # won_scores = (won_raw_scores > 0.5).astype(np.float32)

    #     raise KeyError("functional_group1_base_raw_scores not found in data.batch")

    # g1_format_valid = (f2_arr > 0.1).astype(np.float32)
    # g1_format_scores = g1_format_valid * (0.7 + 0.15 * sop_valid + 0.15 * dop_valid)

    # cfg = data.meta_info.get('config', None) if hasattr(data, 'meta_info') else None
    # algorithm_cfg = cfg.algorithm if (cfg is not None and hasattr(cfg, 'algorithm')) else None
    # functional_cfg = algorithm_cfg.functional_grouped if (algorithm_cfg is not None and hasattr(algorithm_cfg, 'functional_grouped')) else None


    #     + w_g1_reward * (g1_format_valid * group1_base_scores)
    # ).astype(np.float32)

    group1_base_scores = data.non_tensor_batch.get('functional_group1_base_scores', None)
    if group1_base_scores is None:
        raise KeyError("functional_group1_base_scores not found in data.non_tensor_batch")

    f1_valid = (f1_arr > 0).astype(np.float32)
    action_valid = (action_arr > 0).astype(np.float32)
    f2_valid = (f2_arr > 0).astype(np.float32)
    sop_valid = (sop_arr > 0).astype(np.float32)
    dop_valid = (dop_arr > 0).astype(np.float32)
    sop_eff = f2_valid * sop_valid
    dop_eff = sop_valid * dop_valid
    g1_format_valid = ((f2_arr > 0) & (f1_arr > 0)).astype(np.float32)
    g1_format_scores = 0.2 * g1_format_valid + 0.4 * sop_eff + 0.4 * dop_eff

    cfg = data.meta_info.get('config', None) if hasattr(data, 'meta_info') else None
    algorithm_cfg = cfg.algorithm if (cfg is not None and hasattr(cfg, 'algorithm')) else None
    functional_cfg = algorithm_cfg.functional_grouped if (algorithm_cfg is not None and hasattr(algorithm_cfg, 'functional_grouped')) else None

    def _cfg_get(name, default):
        if functional_cfg is not None and hasattr(functional_cfg, name):
            return float(getattr(functional_cfg, name))
        return float(default)

    w_g1_format = _cfg_get('group1_format_weight', 0.5)
    w_g1_reward = _cfg_get('group1_reward_weight', 0.5)

    final_scores = np.zeros(len(data), dtype=np.float32)

    sop_valid = (sop_arr > 0).astype(np.float32) # 1 or 0
    dop_valid = (dop_arr > 0).astype(np.float32) # 1 or 0
    sop_eff = f2_valid * sop_valid # 1 or 0
    dop_eff = sop_valid * dop_valid # 1 or 0
    final_scores = (
        w_g1_format * (0.2 * g1_format_valid + 0.4 * sop_eff + 0.4 * dop_eff)
        # + w_g1_reward * (g1_format_valid * action_valid * sop_eff * dop_eff * group1_base_scores)
        + w_g1_reward * (g1_format_valid * sop_eff * dop_eff * group1_base_scores)
    )

    final_scores = 10 * final_scores  # Follow verl-agent (GiGPO) reward scaling for ALFWorld/WebShop

    for i in range(len(data)):
        reward_tensor[i, valid_response_length[i] - 1] = float(final_scores[i])
        if 'step_rewards' in data.batch.keys():
            data.batch['step_rewards'][i] = float(final_scores[i])

    def mean_exclude_half(arr):
        arr = np.asarray(arr)
        valid_indices = np.abs(arr - 0.5) > 1e-6
        filtered_data = arr[valid_indices]
        return np.mean(filtered_data) if len(filtered_data) > 0 else 0.0

    action_valid_ratio = float(mean_exclude_half(action_arr))
    valid_action_mask = (np.abs(action_arr - 0.5) > 1e-6) & (np.abs(f2_arr - 0.5) > 1e-6) & (np.abs(op_arr - 0.5) > 1e-6)
    if valid_action_mask.any():
        all_correct = (f1_arr[valid_action_mask] > 0.99) & (action_arr[valid_action_mask] > 0.99) & (f2_arr[valid_action_mask] > 0.99) & (op_arr[valid_action_mask] > 0.99)
        pipeline_valid_ratio = np.mean(all_correct)
    else:
        pipeline_valid_ratio = 0.0

    metrics = {
        'episode/score': float(np.mean(final_scores)),
        'episode/won_rate': float(np.mean(won_scores)),
        'episode/action_valid': action_valid_ratio,


    }

    return data, metrics


#     device = data.batch['token_level_scores'].device

#     """
#     Prepare fields for FUNCTIONAL_GROUPED advantage.

#     Group1 (operation side): first turn + middle turn response2
#       - format gate: f2 must be valid, otherwise score=0
#       - format score: 0.7 (f2) + 0.15 (sop) + 0.15 (dop), where sop/dop are only counted when f2 valid
#       - final score: w_g1_format * format_score + w_g1_reward * graph_score

#     Group2 (decision side): middle turn response1 + answer turn
#       - format gate: f1 must be valid, otherwise score=0
#       - format score: 1.0 (if f1 valid else 0)
#       - base reward: step-discounted return (compute_step_discounted_returns)
#       - final score: w_g2_format * format_score + w_g2_reward * base_reward

#     Generated fields in data.batch:
#       - functional_group1_scores
#       - functional_group2_scores
#       - functional_group1_mask
#       - functional_group2_mask
#       - functional_group1_format_scores
#       - functional_group2_format_scores
#       - functional_group1_format_valid
#       - functional_group2_format_valid
#       - functional_group2_discounted_scores
#     """
#         arr_obj = np.asarray(x)
#             arr_float = np.array([float(v) for v in arr_obj], dtype=np.float32)

#     # ------------------------------------------------------------
#     # base reward sources
#     # ------------------------------------------------------------
#     reward_tensor = data.batch['token_level_scores']
#     response_mask = data.batch['response_mask']
#     device = reward_tensor.device

#     task_graph_scores = _to_tensor_float(
#         fill_value_if_none=0.0,
#     )

#     # Vectorized won extraction (last valid token score per sample).
#     # ALFWorld env gives 0 or 10; normalize to binary 0/1 success for grouped reward logic.
#     valid_response_length = response_mask.sum(dim=-1).long().clamp(min=1)
#     row_indices = torch.arange(len(data), device=device)
#     raw_won_scores = reward_tensor[row_indices, valid_response_length - 1].detach().float()
#     em_scores = (raw_won_scores > 0.5).float()  # binary won (kept as em_scores for downstream compat)

#     turn_nos = data.non_tensor_batch.get('turn_no', None)
#     is_terminal_turn = data.non_tensor_batch.get('is_terminal_turn', None)
#     is_answer_turn = data.non_tensor_batch.get('is_answer_turn', None) if is_terminal_turn is None else is_terminal_turn

#     cfg = data.meta_info.get('config', None) if hasattr(data, 'meta_info') else None
#     algorithm_cfg = cfg.algorithm if (cfg is not None and hasattr(cfg, 'algorithm')) else None
#     functional_cfg = algorithm_cfg.functional_grouped if (algorithm_cfg is not None and hasattr(algorithm_cfg, 'functional_grouped')) else None


#     default_gamma = float(getattr(algorithm_cfg, 'gamma')) if (algorithm_cfg is not None and hasattr(algorithm_cfg, 'gamma')) else 0.95

#     # group2 base score: step-discounted return.
#     # Expect rollout loop to provide non_tensor_batch['rewards'] and non_tensor_batch['active_masks'].
#         batch=data,
#         gamma=group2_discount_gamma,
#     ).detach().float().to(device)

#         fill_value_if_none=0.0,
#     )
#         fill_value_if_none=0.0,
#     )


#     # ------------------------------------------------------------
#     # format signals
#     # ------------------------------------------------------------
#     op_list = data.non_tensor_batch.get('is_operation_valid', None)

#     op_list = _to_tensor_float(op_list, fill_value_if_none=1.0)

#     g1_format_valid = (f2_list > 0.1).float()
#     g2_format_valid = (f1_list > 0.1).float()

#     # group1 format score: 0.8(f2) + 0.1(sop) + 0.1(dop)
#     # if f2 invalid => direct 0
#     g1_format_scores = g1_format_valid * (0.7 + 0.15 * sop_valid + 0.15 * dop_valid)

#     # group2 format score: f1 valid -> 1.0 else 0.0
#     g2_format_scores = g2_format_valid.clone()

#     # ------------------------------------------------------------
#     # weighted composition (defaults keep current behavior unless overridden)
#     # ------------------------------------------------------------
#     # group1: format + graph

#     # group2: format + discounted(base)
#     w_g2_format = _cfg_get('group2_format_weight', 0.3)
#     w_g2_reward = _cfg_get('group2_reward_weight', 0.7)


#     g1_valid_mask = g1_format_valid > 0.5
#     g2_valid_mask = g2_format_valid > 0.5

#     )
#         w_g2_format * g2_format_scores[g2_valid_mask] +
#         w_g2_reward * group2_base_scores[g2_valid_mask]
#     )

#     # ------------------------------------------------------------
#     # token-level masks
#     # ------------------------------------------------------------
#     response_mask = data.batch['response_mask']
#     bsz = response_mask.shape[0]
#     device = response_mask.device

#     response1_mask = data.batch.get('response1_mask', None)
#     response2_mask = data.batch.get('response2_mask', None)


#         turn_nos_np = np.asarray(turn_nos)
#         is_answer_np = np.asarray(is_answer_turn).astype(bool)

#         first_turn_idx = torch.from_numpy(turn_nos_np == 0).to(device=device)
#         answer_turn_idx = torch.from_numpy(is_answer_np).to(device=device)
#         mid_turn_idx = ~(first_turn_idx | answer_turn_idx)

#         # first turn -> group1

#         # answer turn -> group2

#         # middle turn split

#     # ------------------------------------------------------------
#     # persist prepared fields
#     # ------------------------------------------------------------

#     functional_grpo_scores = torch.where(
#         em_scores > 0.5,
#         torch.ones_like(g1_format_scores),
#         g1_format_scores,
#     )
#     functional_grpo_token_level_rewards = torch.zeros_like(reward_tensor, dtype=torch.float32)
#     functional_grpo_token_level_rewards[row_indices, valid_response_length - 1] = functional_grpo_scores

#     # for monitoring/debugging


def prepare_functional_reward_fields(data: DataProto) -> DataProto:
    """Prepare the minimal fields required by FUNCTIONAL_GROUPED variants."""
    device = data.batch['response_mask'].device
    response_mask = data.batch['response_mask']
    turn_nos = data.non_tensor_batch.get('turn_no', None)
    is_terminal_turn = data.non_tensor_batch.get('is_terminal_turn', None)

    def _to_tensor_float(x, *, fill_value_if_none=0.0):
        if x is None:
            return torch.full((len(data),), float(fill_value_if_none), dtype=torch.float32, device=device)
        if isinstance(x, torch.Tensor):
            return x.to(device=device, dtype=torch.float32)
        arr_obj = np.asarray(x)
        if arr_obj.dtype == np.object_:
            arr_float = np.array([float(v) for v in arr_obj], dtype=np.float32)
            return torch.from_numpy(arr_float).to(device)
        return torch.as_tensor(arr_obj, dtype=torch.float32, device=device)

    cfg = data.meta_info.get('config', None) if hasattr(data, 'meta_info') else None
    algorithm_cfg = cfg.algorithm if (cfg is not None and hasattr(cfg, 'algorithm')) else None
    functional_cfg = algorithm_cfg.functional_grouped if (algorithm_cfg is not None and hasattr(algorithm_cfg, 'functional_grouped')) else None

    def _cfg_get(name, default):
        if functional_cfg is not None and hasattr(functional_cfg, name):
            return float(getattr(functional_cfg, name))
        return float(default)

    group1_base_scores = _to_tensor_float(
        data.non_tensor_batch.get('functional_group1_base_scores', None),
        fill_value_if_none=0.0,
    )
    if 'functional_group1_base_scores' not in data.non_tensor_batch:
        group1_base_scores = _to_tensor_float(
            data.non_tensor_batch.get('task_graph_credit_scores', None),
            fill_value_if_none=0.0,
        )

    required_format_keys = [
        'is_format_valid',
        'is_action_valid',
        'is_format_valid_2',
        'is_operation_valid_static',
        'is_operation_valid_dynamic',
    ]
    missing_format_keys = [key for key in required_format_keys if key not in data.non_tensor_batch]
    if missing_format_keys:
        raise KeyError(
            f"prepare_functional_reward_fields missing required non_tensor_batch keys: {missing_format_keys}"
        )

    f1_list = _to_tensor_float(data.non_tensor_batch['is_format_valid'])
    action_list = _to_tensor_float(data.non_tensor_batch['is_action_valid'])
    f2_list = _to_tensor_float(data.non_tensor_batch['is_format_valid_2'])
    sop_list = _to_tensor_float(data.non_tensor_batch['is_operation_valid_static'])
    dop_list = _to_tensor_float(data.non_tensor_batch['is_operation_valid_dynamic'])

    sop_valid = (sop_list > 0).float()
    dop_valid = (dop_list > 0).float()
    f1_valid = (f1_list > 0).float()
    f2_valid = (f2_list > 0).float()

    w_g1_format = _cfg_get('group1_format_weight', 0.5)
    w_g1_reward = _cfg_get('group1_reward_weight', 0.5)

    penalty_g1_format_valid = ((f2_list > 0) & (f1_list > 0)).float()
    penalty_sop_eff = f2_valid * sop_valid
    penalty_dop_eff = sop_valid * dop_valid
    functional_penalty_scores = (
        w_g1_format * (0.2 * penalty_g1_format_valid + 0.4 * penalty_sop_eff + 0.4 * penalty_dop_eff)
        # + w_g1_reward * (penalty_g1_format_valid * action_valid * penalty_sop_eff * penalty_dop_eff * group1_base_scores)
        + w_g1_reward * (penalty_g1_format_valid * penalty_sop_eff * penalty_dop_eff * group1_base_scores)
    )
    functional_penalty_scores = 10 * functional_penalty_scores  # Follow verl-agent (GiGPO) reward scaling for ALFWorld/WebShop

    response1_mask = data.batch.get('response1_mask', None)
    response2_mask = data.batch.get('response2_mask', None)

    group1_mask = torch.zeros_like(response_mask, dtype=torch.long, device=device)
    group2_mask = torch.zeros_like(response_mask, dtype=torch.long, device=device)

    if turn_nos is None or is_terminal_turn is None:
        group1_mask = response_mask.long()
    else:
        turn_nos_np = np.asarray(turn_nos)
        is_terminal_np = np.asarray(is_terminal_turn).astype(bool)

        first_turn_idx = torch.from_numpy(turn_nos_np == 0).to(device=device)
        terminal_turn_idx = torch.from_numpy(is_terminal_np).to(device=device)
        mid_turn_idx = ~(first_turn_idx | terminal_turn_idx)

        if first_turn_idx.any():
            group1_mask[first_turn_idx] = response_mask[first_turn_idx].long()

        if terminal_turn_idx.any():
            group2_mask[terminal_turn_idx] = response_mask[terminal_turn_idx].long()

        if mid_turn_idx.any():
            if response1_mask is not None and response2_mask is not None:
                group2_mask[mid_turn_idx] = response1_mask[mid_turn_idx].long()
                group1_mask[mid_turn_idx] = response2_mask[mid_turn_idx].long()
            else:
                raise ValueError("response1_mask or response2_mask is None!")

    data.batch['functional_group1_scores'] = functional_penalty_scores
    data.batch['functional_group2_scores'] = functional_penalty_scores
    data.batch['functional_group1_mask'] = group1_mask
    data.batch['functional_group2_mask'] = group2_mask

    return data


pass
#     """Randomly sample queries and print grouped response segments (group1/group2) by turn."""
#         return

#     query_ids = batch.non_tensor_batch.get('original_sample_idx', None)
#         return

#     traj_uids = batch.non_tensor_batch.get('traj_uid', None)
#     turn_nos = batch.non_tensor_batch.get('turn_no', None)
#     is_answer_turn = batch.non_tensor_batch.get('is_answer_turn', None)

#     responses = batch.batch['responses']
#     response_mask = batch.batch.get('response_mask', None)

#         responses = responses.long()

#     pad_token_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else None

#     query_ids_list = query_ids.tolist() if isinstance(query_ids, np.ndarray) else list(query_ids)
#     unique_query_ids = list(dict.fromkeys(query_ids_list))
#         return

#     sample_q = min(max(1, num_queries), len(unique_query_ids))
#     sampled_query_ids = random.sample(unique_query_ids, sample_q)

#         f"[functional_grouped][debug] sampled_queries={sample_q}, "
#         f"num_trajs_per_query={num_trajs_per_query}, batch_size={len(batch)}"
#     )

#         q_indices = [i for i, q in enumerate(query_ids_list) if q == qid]
#             continue

#         first_idx = min(q_indices, key=lambda x: int(turn_nos[x]) if turn_nos is not None else x)
#         prompt_preview = ""
#             prompt_ids = batch.batch['prompts'][first_idx]
#                 prompt_ids = prompt_ids.long()
#                 prompt_ids = prompt_ids[prompt_ids != pad_token_id]
#             prompt_preview = tokenizer.decode(prompt_ids.tolist(), skip_special_tokens=True).strip()


#         traj_to_indices = defaultdict(list)
#                 traj_to_indices[traj_uids[i]].append(i)
#             traj_to_indices[f"query_{qid}"] = q_indices

#         traj_list = list(traj_to_indices.keys())
#         sample_t = min(max(1, num_trajs_per_query), len(traj_list))
#         sampled_trajs = random.sample(traj_list, sample_t)

#             indices = traj_to_indices[traj_uid]
#             indices = sorted(indices, key=lambda x: int(turn_nos[x]) if turn_nos is not None else x)


#                 resp_ids = responses[idx]
#                 g1_m = group1_mask[idx] > 0.5
#                 g2_m = group2_mask[idx] > 0.5

#                     full_m = response_mask[idx] > 0.5
#                     full_m = torch.ones_like(resp_ids, dtype=torch.bool)

#                 g1_ids = resp_ids[g1_m]
#                 g2_ids = resp_ids[g2_m]
#                 full_ids = resp_ids[full_m]

#                     g1_ids = g1_ids[g1_ids != pad_token_id]
#                     g2_ids = g2_ids[g2_ids != pad_token_id]
#                     full_ids = full_ids[full_ids != pad_token_id]

#                 g1_text = tokenizer.decode(g1_ids.tolist(), skip_special_tokens=True)
#                 g2_text = tokenizer.decode(g2_ids.tolist(), skip_special_tokens=True)
#                 full_text = tokenizer.decode(full_ids.tolist(), skip_special_tokens=True)

#                 turn_no = int(turn_nos[idx]) if turn_nos is not None else -1
#                 answer_flag = bool(is_answer_turn[idx]) if is_answer_turn is not None else False

#                     f"\n[turn={turn_no}, is_answer_turn={answer_flag}] "
#                     f"full_tokens={int(full_m.sum().item())}, "
#                     f"group1_tokens={int(g1_m.sum().item())}, group2_tokens={int(g2_m.sum().item())}"
#                 )


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, step_advantage_w=1.0, gigpo_mode="mean_std_norm", gigpo_enable_similarity=False, gigpo_similarity_thresh=0.95, turn_norm_mode="mean_norm", turn_norm_turn_advantage_w=1.0, **kwargs):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        raise ValueError("Expected 'response_mask' in data.batch, but it was not found.")
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GiGPO:
        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'],
            step_rewards=data.batch['step_rewards'],
            response_mask=data.batch['response_mask'],
            anchor_obs=data.non_tensor_batch['anchor_obs'],
            index=data.non_tensor_batch['uid'],
            traj_index=data.non_tensor_batch['traj_uid'],
            step_advantage_w=step_advantage_w,
            mode=gigpo_mode,
            enable_similarity=gigpo_enable_similarity,
            similarity_thresh=gigpo_similarity_thresh,
            )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.FUNCTIONAL_GROUPED:
        # Build per-sample group scores/masks first (graph for group1, discounted return for group2)
        data = prepare_functional_reward_fields(data)

        advantages = topo_algos.compute_functional_grouped_advantage(
            group1_scores=data.batch['functional_group1_scores'],
            group2_scores=data.batch['functional_group2_scores'],
            group1_mask=data.batch['functional_group1_mask'],
            group2_mask=data.batch['functional_group2_mask'],
            response_mask=data.batch['response_mask'],
            index=data.non_tensor_batch['uid'],
            epsilon=kwargs.get('epsilon', 1e-6),
            remove_std=kwargs.get('remove_std', False),
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = advantages
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: InteractiveTrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GiGPO,
            AdvantageEstimator.TURN_NORM,
            AdvantageEstimator.TASK_GRAPH_CREDIT,
            AdvantageEstimator.MULTI_LEVEL_CREDIT,
            AdvantageEstimator.TURN_TYPE_GROUPED,
            AdvantageEstimator.GRPO_TURN_TYPE_GROUPED,
            AdvantageEstimator.GRPO_FUNCTIONAL_GROUPED,
            AdvantageEstimator.FUNCTIONAL_GROUPED,
            AdvantageEstimator.FUNCTIONAL_GROUPED_PLUS
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    )
            print('validation generation end')
            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            # Convert to int if needed (tokenizer.decode requires integer token IDs)
            if output_ids.dtype in [torch.float32, torch.float64, torch.float16]:
                output_ids = output_ids.long()
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # test_batch = test_batch.union(test_output_gen_batch)

            # Convert responses and prompts to int if needed (tokenizer.decode requires integer token IDs)
            if test_batch.batch["responses"].dtype in [torch.float32, torch.float64, torch.float16]:
                test_batch.batch["responses"] = test_batch.batch["responses"].long()
            if test_batch.batch["prompts"].dtype in [torch.float32, torch.float64, torch.float16]:
                test_batch.batch["prompts"] = test_batch.batch["prompts"].long()

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'val/{k}'] = v

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _get_checkpoint_root(self):
        checkpoint_root = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_root):
            checkpoint_root = os.path.join(os.getcwd(), checkpoint_root)
        return checkpoint_root

    def _get_actor_checkpoint_path(self, global_step: int):
        return os.path.join(self._get_checkpoint_root(), f"global_step_{global_step}", "actor")

    def _find_latest_actor_checkpoint_path(self, max_step: int):
        checkpoint_root = self._get_checkpoint_root()
        if not os.path.exists(checkpoint_root):
            return None

        latest_step = None
        pattern = re.compile(r"global_step_(\d+)")
        for entry in os.listdir(checkpoint_root):
            match = pattern.fullmatch(entry)
            if match is None:
                continue
            step = int(match.group(1))
            if step > max_step:
                continue
            actor_path = os.path.join(checkpoint_root, entry, "actor")
            if not os.path.exists(actor_path):
                continue
            if latest_step is None or step > latest_step:
                latest_step = step

        if latest_step is None:
            return None
        return self._get_actor_checkpoint_path(latest_step)


    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                # input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in batch.batch['input_ids']]
                # exit()

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        #     gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        #     gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)

                        ################ agent-environment loop ###############
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                                                                gen_batch=gen_batch,
                                                                actor_rollout_wg=self.actor_rollout_wg,
                                                                envs=self.envs,
                                                                is_train=True,
                                                                )
                        # (dict_keys(['prompts', 'rollout_log_probs', 'attention_mask', 'input_ids', 'position_ids', 'responses']))
                        """
                        with torch.no_grad():
                            # for key in gen_batch_output.batch.keys():
                            #     print(key, "shape: ", gen_batch_output.batch[key].shape)
                            # print("---------------")
                            gen_batch_output = adjust_batch(self.config, gen_batch_output)
                            output = self.actor_rollout_wg.compute_log_prob(gen_batch_output)
                            gen_batch_output = gen_batch_output.union(output)
                            gen_batch_output.batch["rollout_log_probs"] = gen_batch_output.batch.pop("old_log_probs")
                            # for key in gen_batch_output.batch.keys():
                            #     print(key, "shape: ", gen_batch_output.batch[key].shape)
                            # exit()
                        """
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            # Convert responses and prompts to int if needed (tokenizer.decode requires integer token IDs)
                            if "responses" in batch.batch and batch.batch["responses"].dtype in [torch.float32, torch.float64, torch.float16]:
                                batch.batch["responses"] = batch.batch["responses"].long()
                            if "prompts" in batch.batch and batch.batch["prompts"].dtype in [torch.float32, torch.float64, torch.float16]:
                                batch.batch["prompts"] = batch.batch["prompts"].long()
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # # repeat to align with repeated responses in rollout
                    # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # batch = batch.union(gen_batch_output)
                    del batch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    batch = gen_batch_output

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
                        step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
                            batch=batch,
                            gamma=self.config.algorithm.gamma
                        )
                        batch.batch['step_rewards'] = step_rewards_tensor
                    
                    batch = adjust_batch(self.config, batch)

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})


                        # compute rewards. apply_invalid_action_penalty if available
                        #     batch = prepare_functional_reward_fields(batch)
                        #     batch, invalid_metrics = functional_apply_invalid_action_penalty(
                        #         batch,
                        #         invalid_action_penalty_coef=0.01
                        #     )
                        #     metrics.update(invalid_metrics)
                        #     batch = prepare_functional_reward_fields(batch)
                        #     simple_metrics = compute_simple_invalid_action_metrics(batch)
                        #     metrics.update(simple_metrics)

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', False):
                            batch = prepare_functional_reward_fields(batch)
                            batch, invalid_metrics = functional_apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=0.01
                            )
                            metrics.update(invalid_metrics)
                        else:
                            batch = prepare_functional_reward_fields(batch)

                        pass


                        # """
                        num=2
                        idx = [random.randint(0, len(batch.batch["input_ids"])-1) for _ in range(num)]
                        input_texts = self.tokenizer.batch_decode([batch.batch["input_ids"][i] for i in idx], skip_special_tokens=True)

                        #     responses_with_info_mask = batch.batch["responses_with_info_mask"]
                        #     response_mask = batch.batch["response_mask"]
                        #     pad_token_id = self.tokenizer.pad_token_id

                        #     is_padding = (responses_with_info_mask == pad_token_id)
                        #     is_masked = (response_mask == 0)
                        #     assert torch.all(is_padding == is_masked), \
                        #         f"Mismatch: responses_with_info_mask padding should correspond to response_mask=0"

                        # response_texts = []
                        #     responses = batch.batch["responses"][i]
                        #     response_mask = batch.batch["response_mask"][i]
                        #     masked_responses = responses[response_mask.bool()]
                        #     response_text = self.tokenizer.decode(masked_responses, skip_special_tokens=True)
                        #     response_texts.append(response_text)

                        ## assert len(input_texts) == len(resp_texts)
                        ## assert len(input_texts) == len(batch.non_tensor_batch['is_operation_valid'])
                        # ## if "Research in progress: Engagements to Monica Lynne and Ororo Munroe, but no official marriage confirmed in comics." in input_texts[0]:
                            ## exit()
                        for i, text in zip(idx, input_texts):
                            print(text)
                            print(f"{i} f1: {batch.non_tensor_batch['is_format_valid'][i]}, f2: {batch.non_tensor_batch['is_format_valid_2'][i]}, op: {batch.non_tensor_batch['is_operation_valid'][i]}, sop: {batch.non_tensor_batch['is_operation_valid_static'][i]}, dop: {batch.non_tensor_batch['is_operation_valid_dynamic'][i]}, won: {batch.non_tensor_batch.get('em_rewards', [0]*len(batch))[i]}")
                            print("="*80)
                        
                        # # print('------------------------')
                        # # print(resp_texts[idx])
                        # # print(len(input_texts))
                        # """

                        """
                        input_texts = self.tokenizer.batch_decode(batch.batch["input_ids"], skip_special_tokens=True)
                        # resp_texts = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                        for i in range(len(input_texts)):
                            print(input_texts[i])
                            print("-------------------")
                            print(f"f1: {batch.non_tensor_batch['is_format_valid'][i]}, f2: {batch.non_tensor_batch['is_format_valid_2'][i]}, op: {batch.non_tensor_batch['is_operation_valid'][i]}")
                            print("===================")
                        """
                        # invalid_metrics = monitor_action(batch)
                        # metrics.update(invalid_metrics)

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Extract simple_credit_scores from token_level_scores (original scores before KL)
                        if "token_level_scores" in batch.batch:
                            simple_credit_scores = []
                            for i in range(len(batch)):
                                data_item = batch[i]
                                prompt_len = data_item.batch['prompts'].shape[-1]
                                valid_len = data_item.batch['attention_mask'][prompt_len:].sum()
                                score = batch.batch["token_level_scores"][i, valid_len - 1].item()
                                simple_credit_scores.append(score)
                            batch.batch["simple_credit_scores"] = simple_credit_scores

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity= self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                            turn_norm_mode=self.config.algorithm.turn_norm.mode,
                            turn_norm_turn_advantage_w=self.config.algorithm.turn_norm.turn_advantage_w,
                        )

                        if (
                            os.getenv("FG_DEBUG_SAMPLE_BY_QUERY", "1") == "1"
                        ):
                            pass

                        # grad nan debug
                        adv = batch.batch.get("advantages")
                        ret = batch.batch.get("returns")
                        if adv is not None and (torch.isnan(adv).any() or torch.isinf(adv).any()):
                            print(f"   adv stats: min={adv.min()}, max={adv.max()}, mean={adv.mean()}")
                        if ret is not None and (torch.isnan(ret).any() or torch.isinf(ret).any()):
                            print(f"   ret stats: min={ret.min()}, max={ret.max()}, mean={ret.mean()}")

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            print(batch.batch.keys())
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    should_save_checkpoint = self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0)

                    if should_save_checkpoint:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
