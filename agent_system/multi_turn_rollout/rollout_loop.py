# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import re
import torch
import random
import numpy as np
import copy
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from verl.models.transformers.qwen2_vl import get_rope_index
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data, extract_tag_content, extract_multiple_tags, static_check_operation, strict_format_check, check_dynamic_operation_validity
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict, Tuple, Optional
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

from agent_system.environments.base import to_numpy
from .task import TaskGraphManager
from .credit_allocator import (
    CreditAllocator,
    compute_trajectory_credit_scores,
    compute_trajectory_credit_components,
)

class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.

        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.pad_token_id = tokenizer.pad_token_id

        # Multi-turn dialogue mode flag
        self.use_multi_turn_dialogue_mode = config.env.get('use_multi_turn_dialogue_mode', False)

        self.task_manager = TaskGraphManager(tokenizer=tokenizer)


    def _batch_tokenize(self, texts: List[str]) -> torch.Tensor:
        """Helper to tokenize a list of strings with padding."""
        result = self.tokenizer(
            texts,
            add_special_tokens=False,
            return_tensors='pt',
            padding="longest"
        )['input_ids']

        if result.dtype not in (torch.int32, torch.int64):
            if result.numel() == 0:
                result = torch.empty(result.shape, dtype=torch.long, device=result.device)
            else:
                raise RuntimeError(
                    f"[dtype-debug][_batch-tokenize] unexpected tokenized input_ids dtype: {result.dtype}, "
                    f"shape={tuple(result.shape)}"
                )

        # Debug: Check for invalid token IDs
        max_id = result.max().item() if result.numel() > 0 else 0
        if max_id >= 151936:
            print(f"  Input texts: {texts[:3]}")
            print(f"  Result shape: {result.shape}")
            print(f"  Result[:3, :20]: {result[:3, :20]}")
            invalid_mask = result >= 151936
            invalid_positions = torch.nonzero(invalid_mask)
            print(f"  Invalid positions (first 10): {invalid_positions[:10]}")
            for pos in invalid_positions[:5]:
                row, col = pos[0].item(), pos[1].item()
                print(f"    Position [{row}, {col}]: token_id = {result[row, col].item()}")

        return result

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images) 
        into a format processable by the model.
        
        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]
        
        # Get observation components
        obs_texts = obs.get('text', None)
        obs_images = obs.get('image', None)
        obs_anchors = obs.get('anchor', None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ''
        if obs_text is not None:
            obs_content += obs_text
        else:
            print(f"Warning: No text observation found!")

        
        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])
        
        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False
        )
        
        # Initialize return dict
        row_dict = {}
        
        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                                self.processor.image_token)

        else:
            raw_prompt = prompt_with_chat_template
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask[0],
                )
              ]  # (1, 3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")

        # Build final output dict
        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source
        })

        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch


    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)
        
        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for turn_idx, data in enumerate(total_batch_list[bs]):
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                is_valid = data.get('plan_state_is_default_masks', True)
                if data['active_masks'] and is_valid:
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # turn_idx (which turn in the multi-turn trajectory)
                    data['turn_idx'] = turn_idx
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
        
        # =========================================================================
        # =========================================================================
        if len(effective_batch) > 0:
            left_pad_keys = ['input_ids', 'attention_mask', 'position_ids', 'prompts']
            right_pad_keys = ['responses', 'responses_with_info_mask', 'response_mask', 'info_mask']

            keys_in_batch = effective_batch[0].keys()

            for key in keys_in_batch:
                val = effective_batch[0][key]
                if isinstance(val, torch.Tensor) and val.dim() > 0:
                    
                    is_left_pad = key in left_pad_keys
                    is_right_pad = key in right_pad_keys
                    
                    if not (is_left_pad or is_right_pad):
                        continue

                    max_len = max([item[key].shape[0] for item in effective_batch])
                    
                    if key in ['input_ids', 'responses', 'responses_with_info_mask', 'prompts']:
                        pad_val = self.pad_token_id
                    else:
                        pad_val = 0
                    
                    for item in effective_batch:
                        tensor = item[key]
                        curr_len = tensor.shape[0]
                        if curr_len < max_len:
                            diff = max_len - curr_len
                            # shape: (diff, *other_dims)
                            pad_tensor = torch.full(
                                (diff,) + tensor.shape[1:], 
                                pad_val, 
                                dtype=tensor.dtype, 
                                device=tensor.device
                            )
                            
                            if is_left_pad:
                                # Left Padding: [Pad, Tensor]
                                item[key] = torch.cat([pad_tensor, tensor], dim=0)
                            else:
                                # Right Padding: [Tensor, Pad]
                                item[key] = torch.cat([tensor, pad_tensor], dim=0)
        # =========================================================================

        # Convert trajectory data to DataProto format
        bad_effective_input_ids = [
            {
                'idx': i,
                'dtype': str(item['input_ids'].dtype),
                'shape': tuple(item['input_ids'].shape),
                'keys': list(item.keys()),
            }
            for i, item in enumerate(effective_batch)
            if isinstance(item.get('input_ids'), torch.Tensor)
            and item['input_ids'].dtype not in (torch.int32, torch.int64)
        ]
        if bad_effective_input_ids:
            raise RuntimeError(
                f"[dtype-debug][gather-rollout-effective-batch] found non-integer input_ids before collate: {bad_effective_input_ids[:8]}"
            )

        collated_batch = collate_fn(effective_batch)
        if isinstance(collated_batch.get('input_ids'), torch.Tensor) and collated_batch['input_ids'].dtype not in (torch.int32, torch.int64):
            raise RuntimeError(
                f"[dtype-debug][gather-rollout-after-collate] unexpected input_ids dtype: {collated_batch['input_ids'].dtype}, "
                f"attention_mask={collated_batch['attention_mask'].dtype if 'attention_mask' in collated_batch else 'missing'}, "
                f"position_ids={collated_batch['position_ids'].dtype if 'position_ids' in collated_batch else 'missing'}, "
                f"keys={list(collated_batch.keys())}"
            )

        gen_batch_output = DataProto.from_single_dict(data=collated_batch)
        return gen_batch_output

    def _info_masked_concatenate_with_padding(self,
                prompt: torch.Tensor,
                prompt_with_mask: torch.Tensor,
                response: torch.Tensor,
                info: torch.Tensor = None,
                special: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            # Ensure info is torch.long to prevent dtype promotion during concatenation
            if info.dtype != torch.long:
                info = info.long()
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=torch.long, device=info.device) # information mask
            tensors_with_mask.append(info_mask)

        if special is not None:
            if special.dtype != torch.long:
                special = special.long()
            tensors.append(special)
            tensors_with_mask.append(special)

        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info


    def _safe_truncate(self, 
        contents: List[str], 
        tag: str, 
        max_length: int, 
        device: torch.device) -> List[torch.Tensor]:
        pass
        start_str = f"\n<{tag}>"
        end_str = f"</{tag}>\n"
        
        start_ids = self.tokenizer.encode(start_str, add_special_tokens=False)
        end_ids = self.tokenizer.encode(end_str, add_special_tokens=False)
        overhead = len(start_ids) + len(end_ids)
        
        max_content_len = max_length - overhead
        if max_content_len <= 0:
            print(f"[Warning] max_length {max_length} is too short for tag <{tag}> overhead {overhead}")
            max_content_len = 0 
            
        processed_seqs = []
        
        for content in contents:
            if not content: 
                processed_seqs.append(torch.tensor([], dtype=torch.long, device=device))
                continue
                
            content_ids = self.tokenizer.encode(content, add_special_tokens=False)
            
            if len(content_ids) > max_content_len:
                content_ids = content_ids[:max_content_len]
                
            full_seq = torch.tensor(start_ids + content_ids + end_ids, dtype=torch.long, device=device)
            processed_seqs.append(full_seq)
            
        return processed_seqs

    #     self,
    #     batch: DataProto,
    #     obs: Dict,
    #     active_masks: np.ndarray,
    # ) -> Tuple[DataProto, List[torch.Tensor]]:
    #     """
    #     """
    #     device = batch.batch['input_ids'].device
    #     batch_size = len(batch.batch['input_ids'])

    #     # Debug: Check input for invalid token IDs
    #     prompts = batch.batch['input_ids']
    #     response1s = batch.batch['responses']

    #     prompts_max = prompts.max().item()
    #     response1s_max = response1s.max().item()

    #     prompts = batch.batch['input_ids']      # Left Padded
    #     response1s = batch.batch['responses']   # Right Padded
        
    #     result_texts = []
    #             raw_result = obs['anchor'][i]
    #                 content = "\n".join([str(r) for r in raw_result])
    #                 content = str(raw_result)
    #             result_texts.append(content.strip())

    #     info_ids_list = self._safe_truncate(
    #         contents=result_texts,
    #         tag="information",
    #         max_length=self.config.data.get('max_result_length', 512),
    #         device=device
    #     )

    #     processed_input_ids = []
        
    #         p = prompts[i]
    #         p_real = p[p != self.pad_token_id]
            
    #         r1 = response1s[i]
    #         r1_real = r1[r1 != self.pad_token_id]
            
    #         info_real = info_ids_list[i]
            
    #         combined = torch.cat([p_real, r1_real, info_real], dim=0)

    #             combined = combined[-self.config.data.max_prompt_length:]

    #         processed_input_ids.append(combined)

    #     max_len = max([len(seq) for seq in processed_input_ids])
        
    #     new_input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long, device=device)
    #     new_attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        
    #         seq_len = len(seq)
    #             new_input_ids[i, -seq_len:] = seq
    #             new_attention_mask[i, -seq_len:] = 1
        
    #     new_position_ids = compute_position_id_with_mask(new_attention_mask)
        
    #     next_batch_input = DataProto.from_dict({
    #         "input_ids": new_input_ids,
    #         "attention_mask": new_attention_mask,
    #         "position_ids": new_position_ids
    #     })
    #         next_batch_input.meta_info = batch.meta_info

    
    def create_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Create attention mask from input ids."""
        return torch.where(input_ids != self.pad_token_id, 1, 0)

    def create_position_ids(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Create position ids from attention mask."""
        return (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

    def _create_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Create attention mask (1 for content, 0 for pad)."""
        return (input_ids != self.pad_token_id).long()
    
    def _create_position_ids(self, attention_mask: torch.Tensor) -> torch.Tensor:  
        """Create position ids from attention mask."""  
        return (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

    def _convert_pad_structure(self, tensor: torch.Tensor, pad_to_left: bool = True) -> DataProto:
        mask = tensor != self.pad_token_id if pad_to_left else tensor == self.pad_token_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        return tensor.gather(1, sorted_indices)


    def _concatenate_and_pad(self, tensors: List[torch.Tensor], pad_to_left: bool = True) -> DataProto:
        concatenated = torch.cat(tensors, dim=1)
        padded_concatenated = self._convert_pad_structure(concatenated, pad_to_left)
        
        new_attention_mask = self._create_attention_mask(padded_concatenated)
        new_position_ids = self._create_position_ids(new_attention_mask)
        
        info_mask = None
        if not pad_to_left:
            pad_id = self.pad_token_id
            lens = [(t != pad_id).sum(dim=1) for t in tensors] # [len0, len1, len2]
            
            batch_size, total_len = padded_concatenated.shape
            indices = torch.arange(total_len, device=padded_concatenated.device).unsqueeze(0)
            
            start = lens[0].unsqueeze(1)      # (Batch, 1)
            end = (lens[0] + lens[1]).unsqueeze(1) # (Batch, 1)
            
            info_mask = (indices >= start) & (indices < end)
            info_mask = info_mask.long()

        effective_len = new_attention_mask.sum(dim=1).max().item()
        if pad_to_left:
            max_len = min(self.config.data.max_prompt_length, effective_len)
            slice_idx = slice(-max_len, None) 
        else:
            max_len = min(self.config.data.max_response_length, effective_len)
            slice_idx = slice(None, max_len)

        data_dict = {
            'input_ids': padded_concatenated[:, slice_idx],
            'attention_mask': new_attention_mask[:, slice_idx],
            'position_ids': new_position_ids[:, slice_idx]
        }
        if info_mask is not None:
            data_dict['info_mask'] = info_mask[:, slice_idx]
            
        return DataProto.from_dict(data_dict)

    def convert_pad_structure(self, tensor: torch.Tensor, pad_to_left: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert padding structure and return sorted tensor with indices."""
        mask = tensor != self.pad_token_id if pad_to_left else tensor == self.pad_token_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        return tensor.gather(1, sorted_indices), sorted_indices

    def concatenate_with_padding(self, tensors: List[torch.Tensor], 
                               pad_to_left: bool = True) -> torch.Tensor:
        """Concatenate tensors and handle padding."""
        concatenated = torch.cat(tensors, dim=1)
        padded_tensor, _ = self.convert_pad_structure(concatenated, pad_to_left)
        return padded_tensor

    def _compute_response_mask(self, data: DataProto) -> torch.Tensor:
        """Compute the attention mask for the response part of the sequence.

        This function extracts the portion of the attention mask that corresponds to the model's response,
        which is used for masking computations that should only apply to response tokens.

        Args:
            data (DataProto): The data containing batched model outputs and inputs.

        Returns:
            torch.Tensor: The attention mask for the response tokens.
        """
        responses_with_info_mask = data.batch["responses_with_info_mask"]
        response_mask = (responses_with_info_mask != self.pad_token_id).long()
        response_length = responses_with_info_mask.size(1)
        return response_mask[:, -response_length:]

    def _compute_response1_response2_masks(self, data: DataProto) -> tuple:
        """Compute response1_mask and response2_mask for functional grouping.

        For two-turn samples:
        - response1_mask: marks tokens before info section (first response)
        - response2_mask: marks tokens after info section (second response)

        For single-turn samples:
        - First step: response2_mask is set, response1_mask is zero
        - Answer turn: response1_mask is set, response2_mask is zero

        Args:
            data (DataProto): The data containing batched model outputs and inputs.

        Returns:
            tuple: (response1_mask, response2_mask) both shape (bs, response_length)
        """
        device = data.batch["responses_with_info_mask"].device
        batch_size = data.batch["responses_with_info_mask"].shape[0]
        response_length = data.batch["responses_with_info_mask"].size(1)

        response1_mask = torch.zeros((batch_size, response_length), dtype=torch.long, device=device)
        response2_mask = torch.zeros((batch_size, response_length), dtype=torch.long, device=device)

        responses_ids = data.batch["responses"]
        responses_with_info_ids = data.batch["responses_with_info_mask"]

        ass_token_ids = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        ass_token_len = len(ass_token_ids)

        for i in range(batch_size):
            # Find positions where info is masked (difference between responses and responses_with_info_mask)
            info_mask_positions = (responses_ids[i] != responses_with_info_ids[i])

            if info_mask_positions.any():
                # Two-turn sample: has info section
                info_start = torch.where(info_mask_positions)[0][0].item()
                info_end = torch.where(info_mask_positions)[0][-1].item() + ass_token_len + 1

                # response1: tokens before info
                response1_mask[i, :info_start] = (responses_ids[i, :info_start] != self.pad_token_id).long()
                # response2: tokens after info
                response2_mask[i, info_end:] = (responses_ids[i, info_end:] != self.pad_token_id).long()
            else:
                # No info section. Route the single segment by turn type:
                # - first step -> response2
                # - answer turn / done-without-gen2 fallback -> response1
                if 'turn_no' in data.non_tensor_batch and data.non_tensor_batch['turn_no'][i] == 0:
                    response2_mask[i] = (responses_ids[i] != self.pad_token_id).long()
                elif 'is_answer_turn' in data.non_tensor_batch and data.non_tensor_batch['is_answer_turn'][i]:
                    response1_mask[i] = (responses_ids[i] != self.pad_token_id).long()
                else:
                    response1_mask[i] = (responses_ids[i] != self.pad_token_id).long()

        return response1_mask, response2_mask

    #                                        original_prompts: List[str],
    #                                        response1_texts: List[str],
    #                                        info_texts: List[str],
    #                                        response2_texts: List[str],
    #                                        is_first_step_mask: List[bool],
    #                                        is_answer_turn_mask: List[bool],
    #                                        meta_info: Dict,
    #                                        device) -> DataProto:
    #     """
    #     Compose multi-turn dialogue output with proper handling of different turn types.

    #     First step: prompt -> response2 (use response2 as assistant reply)
    #     Answer turn: prompt -> response1 (use response1 as assistant reply)
    #     Two-turn: prompt -> response1 -> info -> response2

    #     This implementation mimics _update_right_side and _compose_final_output logic.

    #     Args:
    #         original_prompts: Formatted prompt texts with template (batch_size,)
    #         response1_texts: First response strings (batch_size,)
    #         info_texts: Information strings (batch_size,)
    #         response2_texts: Second response strings (batch_size,)
    #         is_first_step_mask: Boolean mask for first step samples (batch_size,)
    #         is_answer_turn_mask: Boolean mask for answer turn samples (batch_size,)
    #         meta_info: Metadata dictionary
    #         device: torch device

    #     Returns:
    #         DataProto with standard fields
    #     """
    #     batch_size = len(original_prompts)

    #     # Step 1: Build left_side (prompt - first user message)
    #     prompt_messages = [
    #         [{"role": "user", "content": original_prompts[i]}]
    #     ]

    #     prompt_texts = [
    #             msg,
    #             tokenize=False,
    #             add_generation_prompt=True  # Add <|im_start|>assistant
    #         )
    #     ]

    #     # Tokenize with left padding (same as single-turn mode)
    #     # original_padding_side = self.tokenizer.padding_side
    #     # self.tokenizer.padding_side = 'left'

    #     prompt_encodings = self.tokenizer(
    #         prompt_texts,
    #         add_special_tokens=False,
    #         return_tensors='pt',
    #         padding_side='left',
    #     )

    #     # self.tokenizer.padding_side = original_padding_side

    #     # Right truncation: keep last max_prompt_length tokens
    #     left_side = {
    #         'input_ids': prompt_encodings['input_ids'][:, -self.config.data.max_prompt_length:].to(device)
    #     }

    #     # Step 2: Initialize right_side with fixed length (same as single-turn mode)
    #     # This ensures all samples in the batch have the same length
    #     right_side = {
    #         'responses': torch.full((batch_size, self.config.data.max_response_length),
    #         'responses_with_info_mask': torch.full((batch_size, self.config.data.max_response_length),
    #     }

    #     # Step 3: Determine which samples are single-turn (first step or answer turn) vs two-turn
    #     is_single_turn_mask = [is_first_step_mask[i] or is_answer_turn_mask[i] for i in range(batch_size)]

    #     # Step 4: For single-turn samples, select the appropriate response
    #     # First step: use response2, Answer turn: use response1
    #     single_turn_response_texts = []
    #             single_turn_response_texts.append(response2_texts[i])
    #             single_turn_response_texts.append(response1_texts[i])
    #             single_turn_response_texts.append("")  # Will be masked out

    #     # Encode single-turn responses
    #     single_turn_encodings = self.tokenizer(
    #         single_turn_response_texts,
    #         add_special_tokens=False,
    #         return_tensors='pt',
    #         padding="longest",
    #         truncation=True,
    #         max_length=self.config.data.max_response_length
    #     ).to(device)

    #     single_turn_ids = single_turn_encodings['input_ids'].clone()
    #         single_turn_ids = single_turn_ids.long()

    #     # Mask out single-turn responses for two-turn samples
    #             single_turn_ids[i, :] = self.pad_token_id

    #     # Update right_side with single-turn responses
    #         right_side = self._update_right_side(
    #             right_side,
    #             cur_responses=single_turn_ids,
    #             next_obs_ids=None
    #         )

    #     # Step 5: For two-turn samples, add response1
    #     response1_with_end_texts = []
    #         text = response1_texts[i].rstrip()
    #             text = f"{text}<|im_end|>\n"
    #         response1_with_end_texts.append(text)

    #     response1_encodings = self.tokenizer(
    #         response1_with_end_texts,
    #         add_special_tokens=False,
    #         return_tensors='pt',
    #         padding="longest",
    #         truncation=True,
    #         max_length=self.config.data.max_response_length
    #     ).to(device)

    #     response1_ids = response1_encodings['input_ids'].clone()
    #         response1_ids = response1_ids.long()

    #     # Mask out response1 for single-turn samples
    #             response1_ids[i, :] = self.pad_token_id

    #     # Update right_side with response1 (only for two-turn samples)
    #         right_side = self._update_right_side(
    #             right_side,
    #             cur_responses=response1_ids,
    #             next_obs_ids=None
    #         )

    #     # Step 6: For two-turn samples, add info
    #     info_formatted_texts = [
    #         # f"<|im_start|>user\n{info_texts[i]}<|im_end|>\n<|im_start|>assistant\n"
    #         f"<|im_start|>user\n<information>{info_texts[i]}</information><|im_end|>\n<|im_start|>assistant\n"
    #     ]

    #     info_encodings = self.tokenizer(
    #         info_formatted_texts,
    #         add_special_tokens=False,
    #         return_tensors='pt',
    #         padding="longest",
    #         truncation=True,
    #         max_length=self.config.data.max_result_length
    #     ).to(device)

    #     info_ids = info_encodings['input_ids'].clone()
    #         info_ids = info_ids.long()

    #     # Mask out info for single-turn samples
    #             info_ids[i, :] = self.pad_token_id

    #     # Update right_side with info (as next_obs_ids, will be masked)
    #         right_side = self._update_right_side(
    #             right_side,
    #             cur_responses=torch.full_like(info_ids, self.pad_token_id),  # Empty response
    #             next_obs_ids=info_ids  # Info as observation, will be masked
    #         )

    #     # Step 7: For two-turn samples, add response2
    #     response2_encodings = self.tokenizer(
    #         response2_texts,
    #         add_special_tokens=False,
    #         return_tensors='pt',
    #         padding="longest",
    #         truncation=True,
    #         max_length=self.config.data.max_response_length
    #     ).to(device)

    #     response2_ids = response2_encodings['input_ids'].clone()
    #         response2_ids = response2_ids.long()

    #     # Mask out response2 for single-turn samples
    #             response2_ids[i, :] = self.pad_token_id

    #     # Update right_side with response2 (only for two-turn samples)
    #     right_side = self._update_right_side(
    #         right_side,
    #         cur_responses=response2_ids,
    #         next_obs_ids=None
    #     )


    #             responses_ids = right_side['responses'][i]
    #             responses_with_info_ids = right_side['responses_with_info_mask'][i]
    #             diff_mask = (responses_ids != responses_with_info_ids)
    #             diff_positions = torch.where(diff_mask)[0]


    #                     original_token_id = responses_ids[pos].item()
    #                     masked_token_id = responses_with_info_ids[pos].item()
    #                     original_token = self.tokenizer.decode([original_token_id], skip_special_tokens=False)
    #                     masked_token = self.tokenizer.decode([masked_token_id], skip_special_tokens=False)


    #     #         print("=" * 80)


    #     # Step 6: Compose final output
    #     final_output = self._compose_final_output(
    #         left_side=left_side,
    #         right_side=right_side,
    #         meta_info=meta_info
    #     )

    #     # Step 7: Create response1_mask and response2_mask for functional grouping
    #     response1_mask = torch.zeros((batch_size, self.config.data.max_response_length), dtype=torch.float32, device=device)
    #     response2_mask = torch.zeros((batch_size, self.config.data.max_response_length), dtype=torch.float32, device=device)

    #                 response2_mask[i] = (right_side['responses'][i] != self.pad_token_id).long()
    #                 response1_mask[i] = (right_side['responses'][i] != self.pad_token_id).long()
    #             responses_ids = right_side['responses'][i]
    #             responses_with_info_ids = right_side['responses_with_info_mask'][i]
    #             info_mask_positions = (responses_ids != responses_with_info_ids)

    #                 info_start = torch.where(info_mask_positions)[0][0].item()
    #                 info_end = torch.where(info_mask_positions)[0][-1].item() + 1
    #                 response1_mask[i, :info_start] = (responses_ids[:info_start] != self.pad_token_id).long()
    #                 response2_mask[i, info_end:] = (responses_ids[info_end:] != self.pad_token_id).long()
    #                 response2_mask[i] = (responses_ids != self.pad_token_id).long()

    #     final_output.batch['response1_mask'] = response1_mask
    #     final_output.batch['response2_mask'] = response2_mask

    #     # Debug: decode masked tokens
    #         responses_ids = right_side['responses'][i]
    #         r1_mask = response1_mask[i]
    #         r2_mask = response2_mask[i]

    #         r1_tokens = responses_ids[r1_mask > 0.5]
    #         r2_tokens = responses_ids[r2_mask > 0.5]

    #         r1_text = self.tokenizer.decode(r1_tokens, skip_special_tokens=False) if r1_tokens.numel() > 0 else "[EMPTY]"
    #         r2_text = self.tokenizer.decode(r2_tokens, skip_special_tokens=False) if r2_tokens.numel() > 0 else "[EMPTY]"


    def _tokenize_info(self, results: List[str], active_mask: np.ndarray, batch_size: int, device: torch.device) -> torch.Tensor:
        max_len = self.config.data.get('max_result_length', 512)
        

        if self.use_multi_turn_dialogue_mode:
            start_tag = f"<|im_start|>user\n<information>"
            end_tag = f"</information><|im_end|>\n"
            end_tag_truncated = f"\"}}</information><|im_end|>\n"
        else:
            start_tag = "\n<information>"
            end_tag = f"</information>\n"
            end_tag_truncated = "\"}</information>\n"

        tag_overhead = len(self.tokenizer.tokenize(start_tag + " " + end_tag_truncated))

        content_max_tokens = max(1, max_len - tag_overhead - 10)

        result_texts = []
        for i in range(batch_size):
            if active_mask[i] and results[i]:
                raw_result = results[i]
                content = "\n".join([str(r) for r in raw_result]) if isinstance(raw_result, list) else str(raw_result)
                content = content.strip()

                content_tokens = self.tokenizer.tokenize(content)
                if len(content_tokens) > content_max_tokens:
                    content_tokens = content_tokens[:content_max_tokens]
                    end_tag = end_tag_truncated
                    # content_tokens.append("...")

                truncated_content = self.tokenizer.convert_tokens_to_string(content_tokens)
                result_texts.append(f"{start_tag}{truncated_content}{end_tag}")
            else:
                if self.use_multi_turn_dialogue_mode:
                    result_texts.append("")
                else:
                    result_texts.append("\n")
        
        info_encodings = self.tokenizer(
            result_texts,
            add_special_tokens=False,
            return_tensors='pt',
            padding="longest",
            truncation=False,
            max_length=max_len
        ).to(device)

        info_ids = info_encodings['input_ids']

        # Debug: Check dtype
        if info_ids.dtype != torch.long:
            info_ids = info_ids.long()

        return info_ids


    def _expand_active_responses_str(
        self, 
        active_responses_str: List[str], 
        active_mask: np.ndarray, 
        batch_size: int
    ) -> List[str]:
        if len(active_responses_str) != active_mask.sum():
            raise ValueError("Number of active responses does not match active mask.")
        
        full_responses_str = [""] * batch_size
        active_indices = np.nonzero(active_mask)[0]  # shape: (num_active,)
        
        for idx, resp_str in zip(active_indices, active_responses_str):
            full_responses_str[idx] = resp_str
            
        return full_responses_str

    def _expand_active_responses_ids(self, active_responses: torch.Tensor, active_mask: np.ndarray, batch_size: int) -> torch.Tensor:
        device = active_responses.device
        seq_len = active_responses.shape[1]
        
        full_responses = torch.full(
            (batch_size, seq_len), self.pad_token_id,
            dtype=active_responses.dtype, device=device
        )
        
        active_indices = torch.nonzero(torch.from_numpy(active_mask).to(device)).squeeze(-1)
        
        full_responses[active_indices] = active_responses
        return full_responses

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        """Process responses to stop at search operation or answer operation."""
        responses_str = self.tokenizer.batch_decode(
            responses,
            skip_special_tokens=True
        )

        # Strip whitespace from each response
        responses_str = [resp.strip() for resp in responses_str]

        responses_str = [resp.split('</search>')[0] + '</search>'
                 if '</search>' in resp 
                 else resp.split('</answer>')[0] + '</answer>'
                 if '</answer>' in resp 
                 else resp
                 for resp in responses_str]

        responses = self._batch_tokenize(responses_str)
        return responses, responses_str
    

    def _postprocess_responses2(self, responses: torch.Tensor) -> torch.Tensor:
        """Process responses to stop at search operation or answer operation."""
        
        def normalize_newlines(text):
            return re.sub(r'(\r\n|\r|\n){2,}', '\n', text)
        
        responses_str = self.tokenizer.batch_decode(
            responses,
            skip_special_tokens=True
        )

        # Strip whitespace from each response
        responses_str = [normalize_newlines(resp.strip()) for resp in responses_str]

        final_responses_str = []
        for resp in responses_str:
            resp = resp.split('</summary>')[0] + '</summary>' if '</summary>' in resp else resp
            # resp = '<think>' + resp.split('<think>')[-1] if '<think>' in resp else resp
            # resp = normalize_newlines(resp)
            final_responses_str.append(resp)

        responses = self._batch_tokenize(final_responses_str)
        return responses, final_responses_str

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict) -> Tuple[Dict, Dict]:
        """Compose final generation output."""
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']
        
        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.create_attention_mask(left_side['input_ids']),
            self.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([
            self.create_attention_mask(left_side['input_ids']),
            self.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        final_output['position_ids'] = self.create_position_ids(
            final_output['attention_mask']
        )
        
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(meta_info)
        
        return final_output

    def _update_rolling_state(self, rollings: DataProto,
                            next_obs_ids: torch.Tensor) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        new_input_ids = self.concatenate_with_padding([
            rollings.batch['input_ids'],
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self._create_attention_mask(new_input_ids)
        new_position_ids = self._create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        # max_len = min(self.config.data.max_prompt_length, effective_len)
        max_len = self.config.data.max_prompt_length

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })
        
        return new_rollings

    def _update_right_side(self, right_side: Dict,
                          cur_responses: torch.Tensor,
                          next_obs_ids: torch.Tensor = None,
                          special_ids: torch.Tensor = None) -> Dict:
        """Update right side state."""


        if next_obs_ids != None:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    next_obs_ids,
                    special_ids,
                    pad_to_left=False
                )
        else:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    pad_to_left=False
                )


        # effective_len = self._create_attention_mask(responses).sum(dim=1).max()
        # max_len = min(self.config.data.max_prompt_length, effective_len)
        # max_len = self.config.data.max_prompt_length
        max_len = self.config.data.max_response_length

        return {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len]}

    def exec_operation(self, plan_state: str, plan_action: Optional[List], reasoning_content: str, operation_static_valid: int) -> str:
        updated_plan_state = plan_state
        error_message = []

        if plan_action is None:
            error_message.append("")
            return updated_plan_state, error_message
        elif not operation_static_valid:
            error_message.append("Neither empty nor legal operation.")
            return updated_plan_state, error_message
        
        try:
            self.task_manager.load_state_from_xml(plan_state)
        except ValueError as e: 
            raise ValueError(f"Critical error loading XML state: {e}\n{plan_state}")

        exe_finised = False
        for func_call in plan_action:
            if not func_call["is_valid"]:
                error_message.extend(func_call["errors"])
                exe_finised = True
            
            if not exe_finised:
                func_name = func_call["function"]
                kwargs = func_call["args"]
                try:
                    if func_name == "ADD_TASK":
                        self.task_manager.add_task(**kwargs)
                    elif func_name == "DEL_TASK":
                        self.task_manager.del_task(id=kwargs.get("id"), reasoning_content=reasoning_content)
                    elif func_name == "ACTIVATE_TASK":
                        self.task_manager.activate_task(id=kwargs["id"])
                    elif func_name == "UPDATE_TASK_RESULT":
                        self.task_manager.update_task_result(**kwargs)
                        #     exit()
                except Exception as e:
                    error_message.append(f"Error executing {func_name}: {str(e)}")
                    exe_finised = True

        self.task_manager.semantic_check()
        updated_plan_state = self.task_manager.dump_state_to_xml()

        return updated_plan_state, error_message

    def parse_operation(self, responses: List[str]):
        plan_actions: List[str] = []
        plan_reasoning_contents: List[str] = []
        memory_contents: List[str] = []
        format_valids: List[int] = [1] * len(responses)
        static_operation_valids: List[int] = [1] * len(responses)

        re_think_block = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
        re_reason_block = re.compile(r"<reason>(.*?)</reason>", re.IGNORECASE | re.DOTALL)
        re_operation_block = re.compile(r"<operation>(.*?)</operation>", re.IGNORECASE | re.DOTALL)
        re_memory_block = re.compile(r"<summary>(.*?)</summary>", re.IGNORECASE | re.DOTALL)

        for i, response in enumerate(responses):
            if not strict_format_check(response): format_valids[i] = 0

            t = re_think_block.search(response)
            if not t:
                t = re_reason_block.search(response)
            plan_reasoning_contents.append(t.group(1).strip() if t else "")

            o = re_operation_block.search(response)
            m = re_memory_block.search(response)

            if o is not None:
                operation_content = o.group(1).strip()
                operation_content = "\n".join(
                    line.strip()
                    for line in operation_content.splitlines()
                    if line.strip()
                )
                static_check_results = static_check_operation(operation_content)
                is_operation_valid = static_check_results["overall_valid"]
                operation_calling_lst = static_check_results["call_reports"]

                plan_actions.append(operation_calling_lst)
                static_operation_valids[i] = int(is_operation_valid)
            else:
                plan_actions.append(None)
                static_operation_valids[i] = 0

            memory = m.group(1).strip() if m else None
            memory_contents.append(memory)

        return plan_actions, plan_reasoning_contents, memory_contents, format_valids, static_operation_valids

    def _inject_answer_turn_update_actions(
        self,
        plan_actions: List[Optional[List]],
        static_operation_valids: List[int],
        plan_states: List[str],
        just_done_mask: np.ndarray,
    ) -> Tuple[List[Optional[List]], List[int]]:
        auto_complete_result = "Determine the answer from known information"

        for i, should_inject in enumerate(just_done_mask):
            if not should_inject:
                continue

            try:
                self.task_manager.load_state_from_xml(plan_states[i])
            except Exception:
                continue

            active_tasks = []
            for tid, task in self.task_manager.tasks.items():
                status = task.get("status")
                if status == "ACTIVE":
                    active_tasks.append((tid, task))

            if len(active_tasks) != 1:
                continue

            task_id, task = active_tasks[0]
            deps_done = True
            for dep_id in task.get("dependence", []):
                if dep_id in self.task_manager.tasks and self.task_manager.tasks[dep_id].get("status") != "DONE":
                    deps_done = False
                    break
            if not deps_done:
                continue

            assert plan_actions[i] is None, (
                f"Expected answer-turn plan_actions[{i}] to be None before synthetic UPDATE_TASK_RESULT injection, "
                f"but got {plan_actions[i]}"
            )

            plan_actions[i] = [{
                "function": "UPDATE_TASK_RESULT",
                "args": {
                    "id": task_id,
                    "result": auto_complete_result,
                },
                "is_valid": True,
                "errors": [],
            }]
            static_operation_valids[i] = 1

        return plan_actions, static_operation_valids

    def _compute_time_based_credit_scores(
        self,
        batch_size: int,
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        total_batch_list: List[List[Dict]],
        max_turn: int,
        alpha: float = 0.1,
        k: float = 0.8
    ) -> List[np.ndarray]:
        traj_time_credit_scores = []

        for i in range(batch_size):
            em = episode_rewards[i]

            f_em = 2.0 * em - 1.0

            actual_steps = len(total_batch_list[i])
            max_step = max(actual_steps - 1, 1)

            z = f_em * (max_turn - k * max_step)
            episode_score = 1.0 / (1.0 + np.exp(-z))

            turn_scores = []
            for step_idx in range(actual_steps):
                tau = np.clip(step_idx / max_step, 0.0, 1.0)

                # turn_score = episode_score + α * F(EM) * (1.0 - τ)
                turn_score = episode_score + alpha * f_em * (1.0 - tau)
                turn_scores.append(turn_score)

            traj_time_credit_scores.append(np.array(turn_scores, dtype=np.float32))

        return traj_time_credit_scores

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
        
        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """

        batch_size = len(gen_batch.batch)

        # Initial observations from the environment
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

        # Save formatted prompts for multi-turn dialogue composition
        # Use obs['text'] which contains the full formatted prompt with template
        original_prompts = obs['text']  # List[str], formatted prompt texts with template

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)

        # ============================================================
        # Save original_sample_idx and rollout_idx for each trajectory
        # This is needed for cold start data generation to correctly track
        # which original sample and rollout each trajectory belongs to
        # ============================================================
        original_sample_indices = np.zeros(batch_size, dtype=np.int32)
        rollout_indices = np.zeros(batch_size, dtype=np.int32)
        if self.config.env.rollout.n > 0:
            for i in range(batch_size):
                original_sample_indices[i] = i // self.config.env.rollout.n
                rollout_indices[i] = i % self.config.env.rollout.n
        # ============================================================
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)

        # ============================================================
        # ============================================================
        stop_next_turn_counts = np.zeros(batch_size, dtype=np.float32)
        traj_operations_history = [[] for _ in range(batch_size)]
        traj_tasks_state = [[] for _ in range(batch_size)]
        traj_final_tasks_state = [{} for _ in range(batch_size)]
        traj_full_tasks_history = [{} for _ in range(batch_size)]
        traj_is_answer_turn = [[] for _ in range(batch_size)]
        # ============================================================

        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            # 1. Prepare Batch with Initial Prompt
            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            # input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in batch.batch['input_ids']]

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )
            """
            (TaskRunner pid=3855844) anchor_obs output shape:  (24,)
            (TaskRunner pid=3855844) index output shape:  (24,)
            (TaskRunner pid=3855844) data_source output shape:  (24,)
            (TaskRunner pid=3855844) ----------------------
            (TaskRunner pid=3855844) ----------------------
            """

            # exit()

            batch_input.meta_info = gen_batch.meta_info

            current_prompts = batch_input.batch['input_ids'] 
            device = current_prompts.device

            # -------------------------------------------------------------
            # Phase 2: First Generation (Prompt -> Action/SearchQuery)
            # -------------------------------------------------------------
            # Pad to be divisible by dp_size for multi-gpu inference
            if _step > 0:
                batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
                batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
                # # unpad
                batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)
                """
                (TaskRunner pid=2898418) raw_prompt output shape:  (24, 1)
                (TaskRunner pid=2898418) ----------------------
                (TaskRunner pid=2898418) rollout_log_probs output shape:  torch.Size([24, 2048])
                (TaskRunner pid=2898418) input_ids output shape:  torch.Size([24, 6144])
                (TaskRunner pid=2898418) attention_mask output shape:  torch.Size([24, 6144])
                (TaskRunner pid=2898418) prompts output shape:  torch.Size([24, 4096])
                (TaskRunner pid=2898418) position_ids output shape:  torch.Size([24, 6144])
                (TaskRunner pid=2898418) responses output shape:  torch.Size([24, 2048])
                (TaskRunner pid=2898418) ----------------------
                """
            else:
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                batch_input.pop(
                    # batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )
                batch_output = batch_input
                """
                (TaskRunner pid=2817531) ----------------------
                (TaskRunner pid=2817531) input_ids output shape:  torch.Size([24, 4096])
                (TaskRunner pid=2817531) attention_mask output shape:  torch.Size([24, 4096])
                (TaskRunner pid=2817531) position_ids output shape:  torch.Size([24, 4096])
                (TaskRunner pid=2817531) ----------------------
                """
            
            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid
            # Save original_sample_idx and rollout_idx for cold start data generation
            batch.non_tensor_batch['original_sample_idx'] = original_sample_indices
            batch.non_tensor_batch['rollout_idx'] = rollout_indices
            batch = batch.union(batch_output)

            
            # -------------------------------------------------------------
            # Phase 3: Environment Step (Execute Search)
            # -------------------------------------------------------------
            end_token_ids = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
            if _step > 0:
                if batch.batch['responses'].dtype not in (torch.int32, torch.int64):
                    raise RuntimeError(
                        f"[dtype-debug][before-postprocess-r1] unexpected batch responses dtype: {batch.batch['responses'].dtype}, "
                        f"shape={tuple(batch.batch['responses'].shape)}"
                    )
                responses_ids, responses_str = self._postprocess_responses(batch.batch['responses'])
                if responses_ids.dtype not in (torch.int32, torch.int64):
                    raise RuntimeError(
                        f"[dtype-debug][after-postprocess-r1] unexpected responses_ids dtype: {responses_ids.dtype}, "
                        f"shape={tuple(responses_ids.shape)}"
                    )
                responses_ids = torch.cat(
                    [
                        responses_ids,
                        torch.tensor(end_token_ids, dtype=responses_ids.dtype, device=responses_ids.device)[None, :]
                        .expand(responses_ids.size(0), -1)
                    ],
                    dim=1
                )
            else:
                responses_str = [""] * batch_size
            results, em_rewards, dones, infos = envs.step(responses_str)
            
            if _step == 0:
                results = [""] * batch_size
                for info in infos: info["is_format_valid"] = to_numpy(1)
            
            if len(dones.shape) == 2:
                dones = dones.squeeze(1)
            is_done = np.logical_or(is_done, dones)
            just_done_mask = (
                active_masks.astype(bool)
                & np.array(['<answer>' in resp and '</answer>' in resp for resp in responses_str], dtype=bool)
            )
            gen2_active_masks = active_masks.astype(bool) & (~just_done_mask)

            info_ids = self._tokenize_info(results, gen2_active_masks, batch_size, device)

            if self.use_multi_turn_dialogue_mode:
                ass_token_ids = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
                ass_token_len = len(ass_token_ids)

                special_ids = torch.full((batch_size, ass_token_len), self.pad_token_id, dtype=torch.long, device=device)
                for i in range(batch_size):
                    if gen2_active_masks[i] and results[i]:
                        special_ids[i] = torch.tensor(ass_token_ids, dtype=torch.long, device=device)

                info_ids_with_special = torch.cat([info_ids, special_ids], dim=1)
            else:
                info_ids_with_special = info_ids
                special_ids = None

            batch.batch.pop('rollout_log_probs', None)

            batch_v2 = self._update_rolling_state(
                batch,
                info_ids_with_special
            )

            # =============================================================
            # =============================================================

           
            active_indices = torch.nonzero(torch.from_numpy(gen2_active_masks).to(device)).squeeze(-1)
            if len(active_indices) > 0:
                active_batch_dict = {k: v[active_indices] for k, v in batch_v2.batch.items()}
                active_batch_proto = DataProto.from_dict(active_batch_dict)
                active_batch_proto.meta_info = batch_v2.meta_info
                
                # Generate (Prompt + R1 + Info -> R2)
                active_padded, pad_size_2 = pad_dataproto_to_divisor(active_batch_proto, actor_rollout_wg.world_size)

                active_output_padded = actor_rollout_wg.generate_sequences(active_padded)

                active_output = unpad_dataproto(active_output_padded, pad_size=pad_size_2)

                # exit()
                

                if active_output.batch['responses'].dtype not in (torch.int32, torch.int64):
                    raise RuntimeError(
                        f"[dtype-debug][before-postprocess-r2] unexpected active_output responses dtype: {active_output.batch['responses'].dtype}, "
                        f"shape={tuple(active_output.batch['responses'].shape)}"
                    )
                responses2_ids, responses2_str = self._postprocess_responses2(active_output.batch['responses'])
                if responses2_ids.dtype not in (torch.int32, torch.int64):
                    raise RuntimeError(
                        f"[dtype-debug][after-postprocess-r2] unexpected responses2_ids dtype: {responses2_ids.dtype}, "
                        f"shape={tuple(responses2_ids.shape)}"
                    )
                responses2_ids = torch.cat(
                    [
                        responses2_ids,
                        torch.tensor(end_token_ids, dtype=responses2_ids.dtype, device=responses2_ids.device)[None, :]
                        .expand(responses2_ids.size(0), -1)
                    ],
                    dim=1
                )
                responses2_ids = self._expand_active_responses_ids(
                    responses2_ids, gen2_active_masks, batch_size
                )
                responses2_str = self._expand_active_responses_str(
                    responses2_str, gen2_active_masks, batch_size
                )
            else:
                responses2_str = ["" for _ in range(batch_size)]
                responses2_ids = torch.full((batch_size, self.config.data.max_response_length), self.pad_token_id, dtype=torch.long, device=device)
                # response2 = torch.empty((batch_size, 0), dtype=torch.long, device=device)

            # responses2_ids, responses2_str = self._postprocess_responses2(active_output.batch['responses'])

            plan_actions, plan_reasonings, working_mems, format_valids, static_operation_valids = self.parse_operation(responses2_str)

            last_plan_states = envs.memory.fetch_plan_state()
            last_working_mems = envs.memory.fetch_working_memory()

            # ============================================================
            # ============================================================

            plan_actions, static_operation_valids = self._inject_answer_turn_update_actions(
                plan_actions=plan_actions,
                static_operation_valids=static_operation_valids,
                plan_states=last_plan_states,
                just_done_mask=just_done_mask,
            )

            dynamic_operation_valids = []
            dynamic_error_lists = []
            for plan_action in plan_actions:
                is_dynamic_valid, dynamic_errors = check_dynamic_operation_validity(plan_action)
                dynamic_operation_valids.append(is_dynamic_valid)
                dynamic_error_lists.append(dynamic_errors)

            current_step_plan_state_valid = np.array([
                (not envs.memory.is_default_plan_state(ps)) if _step > 0 else True
                for ps in last_plan_states
            ], dtype=bool)
            exec_results = [
                self.exec_operation(state, action, reason, valid)
                for state, action, reason, valid in zip(last_plan_states, plan_actions, plan_reasonings, static_operation_valids)
            ]
            plan_states, exec_error_lists = zip(*exec_results) if exec_results else ([], [])
            plan_states = list(plan_states)

            error_lists = []
            for i in range(len(plan_actions)):
                combined_errors = []
                if i < len(dynamic_error_lists):
                    combined_errors.extend(dynamic_error_lists[i])
                if i < len(exec_error_lists):
                    combined_errors.extend(exec_error_lists[i])
                error_lists.append(combined_errors)

            #         exit()

            # idx = 1

            #                 plan_states[i] = self.task_manager.dump_state_to_xml()
            #             pass

            for i in range(batch_size):
                dop_valid = bool(dynamic_operation_valids[i]) and not bool(error_lists[i])
                if not (bool(static_operation_valids[i]) and dop_valid):
                    plan_states[i] = last_plan_states[i]
                    # Use fetch_working_memory() which reads from the separate tracking
                    # list (mirrors fetch_plan_state pattern), not from _data[-1] which
                    # may contain a None summary from the freshly appended envs.step() record.
                    working_mems[i] = last_working_mems[i]

            envs.update_plan_state(plan_states)
            # out_state = envs.memory.fetch_plan_state()[idx]
            envs.update_working_memory(working_mems)

            # ============================================================
            # ============================================================
            for i in range(batch_size):
                turn_ops = []
                if active_masks[i]:
                    plan_action = plan_actions[i] if i < len(plan_actions) else None
                    if plan_action is not None:
                        for func_call in plan_action:
                            if func_call is None or not func_call.get("is_valid", False):
                                continue

                            func_name = func_call.get("function")
                            kwargs = func_call.get("args", {})

                            if func_name == "ADD_TASK":
                                turn_ops.append({
                                    "operation_type": "ADD_TASK",
                                    "task_id": kwargs.get("id"),
                                    "turn_idx": _step,
                                })
                            elif func_name == "UPDATE_TASK_RESULT":
                                turn_ops.append({
                                    "operation_type": "UPDATE_TASK_RESULT",
                                    "task_id": kwargs.get("id"),
                                    "turn_idx": _step,
                                })
                            elif func_name == "DEL_TASK":
                                turn_ops.append({
                                    "operation_type": "DEL_TASK",
                                    "task_id": kwargs.get("id"),
                                    "turn_idx": _step,
                                })

                        for op in turn_ops:
                            if op["operation_type"] == "DEL_TASK":
                                task_id = op["task_id"]
                                if task_id in traj_final_tasks_state[i]:
                                    traj_full_tasks_history[i][task_id] = copy.deepcopy(
                                        traj_final_tasks_state[i][task_id]
                                    )

                traj_operations_history[i].append(turn_ops)

                try:
                    self.task_manager.load_state_from_xml(plan_states[i])
                    current_tasks = copy.deepcopy(self.task_manager.tasks)
                except Exception:
                    current_tasks = copy.deepcopy(traj_final_tasks_state[i])

                traj_tasks_state[i].append(copy.deepcopy(current_tasks))
                traj_final_tasks_state[i] = current_tasks

                for task_id, task_info in current_tasks.items():
                    traj_full_tasks_history[i][task_id] = copy.deepcopy(task_info)
            # ============================================================

            #     info['is_memory_valid'] = 0.5 if done else mem_format_valid
            
            for i, (info, valid) in enumerate(zip(infos, format_valids)):
                info['is_format_valid_2'] = int(valid)

            for i, (info, static_valid, dynamic_valid, error_list) in enumerate(zip(infos, static_operation_valids, dynamic_operation_valids, error_lists)):
                info['is_operation_valid'] = int(bool(static_valid) and bool(dynamic_valid) and not bool(error_list))
                info['is_operation_valid_static'] = int(bool(static_valid))
                info['is_operation_valid_dynamic'] = int(bool(dynamic_valid) and not bool(error_list))
            # =============================================================
            # Phase 6: Final Assembly & Masking
            # =============================================================

            # =========================================================
            # Original Concatenation Mode (LEGACY)
            # =========================================================
            # Structure: [Prompt, R1, Info, R2] as single sequence

            if 'cached_step_right_side' not in locals():
                self.cached_step_right_side = {
                    'responses': torch.full((batch_size, self.config.data.max_response_length),
                                            self.pad_token_id, dtype=torch.long, device=device),
                    'responses_with_info_mask': torch.full((batch_size, self.config.data.max_response_length),
                                            self.pad_token_id, dtype=torch.long, device=device)
                }
            step_right_side = self.cached_step_right_side

            if _step > 0:
                step_right_side = self._update_right_side(
                    step_right_side,
                    cur_responses=responses_ids,
                    next_obs_ids=info_ids,
                    special_ids=special_ids
                )

            step_right_side = self._update_right_side(
                step_right_side,
                cur_responses=responses2_ids
            )

            original_left_side = {'input_ids': current_prompts[:, -self.config.data.max_prompt_length:]}
            if original_left_side['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][before-compose-left-side] unexpected left_side input_ids dtype: {original_left_side['input_ids'].dtype}, "
                    f"shape={tuple(original_left_side['input_ids'].shape)}"
                )
            if step_right_side['responses'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][before-compose-right-side] unexpected right_side responses dtype: {step_right_side['responses'].dtype}, "
                    f"responses_with_info_mask={step_right_side['responses_with_info_mask'].dtype if 'responses_with_info_mask' in step_right_side else 'missing'}, "
                    f"response_shape={tuple(step_right_side['responses'].shape)}"
                )

            final_output_proto = self._compose_final_output(
                left_side=original_left_side,
                right_side=step_right_side,
                meta_info=gen_batch.meta_info
            )

            if final_output_proto.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][before-batch-update-final-output-active] unexpected final_output input_ids dtype: {final_output_proto.batch['input_ids'].dtype}, "
                    f"attention_mask={final_output_proto.batch['attention_mask'].dtype if 'attention_mask' in final_output_proto.batch else 'missing'}, "
                    f"position_ids={final_output_proto.batch['position_ids'].dtype if 'position_ids' in final_output_proto.batch else 'missing'}, "
                    f"keys={list(final_output_proto.batch.keys())}"
                )
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][before-batch-update-existing-batch-active] unexpected existing batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )
            batch.batch.update(final_output_proto.batch)
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][after-batch-update-active] unexpected batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )
            batch.batch['response_mask'] = self._compute_response_mask(batch)
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][after-response-mask-active] unexpected batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"response_mask={batch.batch['response_mask'].dtype if 'response_mask' in batch.batch else 'missing'}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )
            batch.non_tensor_batch['turn_no'] = np.full(batch_size, _step, dtype=int)
            batch.non_tensor_batch['is_answer_turn'] = just_done_mask.astype(bool)

            response1_mask, response2_mask = self._compute_response1_response2_masks(batch)
            batch.batch['response1_mask'] = response1_mask
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][after-response1-mask-active] unexpected batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"response1_mask={batch.batch['response1_mask'].dtype if 'response1_mask' in batch.batch else 'missing'}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )
            batch.batch['response2_mask'] = response2_mask
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64):
                raise RuntimeError(
                    f"[dtype-debug][after-response2-mask-active] unexpected batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"response2_mask={batch.batch['response2_mask'].dtype if 'response2_mask' in batch.batch else 'missing'}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )

            
            # =================================== 20251224 end ====================================


            # Cleanup
            del batch_output, final_output_proto
            if not self.use_multi_turn_dialogue_mode:
                del step_right_side

            # ====================================================
            
            if len(em_rewards.shape) == 2:
                em_rewards = em_rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            print(sum(dones), "/", len(dones), "dones at step ", _step)

            if 'is_format_valid' in infos[0]:
                batch.non_tensor_batch['is_format_valid'] = np.array([info['is_format_valid'] for info in infos], dtype=np.float32)
            else:
                batch.non_tensor_batch['is_format_valid'] = np.ones(batch_size, dtype=np.float32)
            if 'is_format_valid_2' in infos[0]:
                batch.non_tensor_batch['is_format_valid_2'] = np.array([info['is_format_valid_2'] for info in infos], dtype=np.float32)
            else:
                batch.non_tensor_batch['is_format_valid_2'] = np.ones(batch_size, dtype=np.float32)
            batch.non_tensor_batch['is_format_valid_2'][just_done_mask] = 0.5

            # stop_next_turn_mask = (
            #     active_masks.astype(bool)
            #     & (_step > 0)
            #     & (~just_done_mask.astype(bool))
            #     & (batch.non_tensor_batch['is_format_valid_2'] <= 0)
            # )
            # is_done = np.logical_or(is_done, stop_next_turn_mask)
            # stop_next_turn_counts += stop_next_turn_mask.astype(np.float32)

            # ============================================================
            # ============================================================
            for i in range(batch_size):
                traj_is_answer_turn[i].append(bool(just_done_mask[i]))
            # ============================================================

            if 'is_operation_valid' in infos[0]:
                batch.non_tensor_batch['is_operation_valid'] = np.array([info['is_operation_valid'] for info in infos], dtype=np.float32)
            else:
                batch.non_tensor_batch['is_operation_valid'] = np.ones(batch_size, dtype=np.float32)
            if 'is_operation_valid_static' in infos[0]:
                batch.non_tensor_batch['is_operation_valid_static'] = np.array([info['is_operation_valid_static'] for info in infos], dtype=np.float32)
            else:
                batch.non_tensor_batch['is_operation_valid_static'] = np.ones(batch_size, dtype=np.float32)
            if 'is_operation_valid_dynamic' in infos[0]:
                batch.non_tensor_batch['is_operation_valid_dynamic'] = np.array([info['is_operation_valid_dynamic'] for info in infos], dtype=np.float32)
            else:
                batch.non_tensor_batch['is_operation_valid_dynamic'] = np.ones(batch_size, dtype=np.float32)
            batch.non_tensor_batch['is_operation_valid'][just_done_mask] = 0.5
            batch.non_tensor_batch['is_operation_valid_static'][just_done_mask] = 0.5
            batch.non_tensor_batch['is_operation_valid_dynamic'][just_done_mask] = 0.5

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            
            batch.non_tensor_batch['em_rewards'] = torch_to_numpy(em_rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True).astype(bool)
            batch.non_tensor_batch['plan_state_is_default_masks'] = torch_to_numpy(current_step_plan_state_valid, is_object=True).astype(bool)


            batch.non_tensor_batch['rewards'] = torch_to_numpy(em_rewards, is_object=True)

            # Create reward tensor, only assign rewards for active environments
            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_rewards[active_masks] += torch_to_numpy(em_rewards)[active_masks]
            episode_lengths[active_masks] += 1


            # Update episode lengths for active environments
            if batch.batch['input_ids'].dtype not in (torch.int32, torch.int64, torch.long):
                raise RuntimeError(
                    f"[dtype-debug][before-to-list-of-dict] unexpected batch input_ids dtype: {batch.batch['input_ids'].dtype}, "
                    f"attention_mask={batch.batch['attention_mask'].dtype if 'attention_mask' in batch.batch else 'missing'}, "
                    f"position_ids={batch.batch['position_ids'].dtype if 'position_ids' in batch.batch else 'missing'}, "
                    f"keys={list(batch.batch.keys())}"
                )
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update observations for next step
            obs = {
                "text": envs.build_text_obs(results),
                "image": None,
                "anchor": results.copy()
            }

            # Break if all environments are done
            if is_done.all():
                break

        # ============================================================
        # ============================================================
        traj_credit_scores = []
        traj_credit_components = []
        for i in range(batch_size):
            score = float(episode_rewards[i])

            answer_turn_indices = [turn_idx for turn_idx, is_answer in enumerate(traj_is_answer_turn[i]) if is_answer]

            if len(traj_operations_history[i]) > 0 and len(traj_final_tasks_state[i]) > 0:
                turn_scores = compute_trajectory_credit_scores(
                    traj_operations_history=traj_operations_history[i],
                    final_tasks=traj_final_tasks_state[i],
                    full_tasks_history=traj_full_tasks_history[i],
                    score=score,
                    max_turn=self.config.env.max_steps,  # Pass max_turn parameter
                    answer_turn_indices=answer_turn_indices  # Pass answer turn indices
                )
                credit_components = compute_trajectory_credit_components(
                    traj_operations_history=traj_operations_history[i],
                    final_tasks=traj_final_tasks_state[i],
                    full_tasks_history=traj_full_tasks_history[i],
                    tasks_state_snapshots=traj_tasks_state[i],
                    score=score,
                    max_turn=self.config.env.max_steps,
                    answer_turn_indices=answer_turn_indices,
                )
                traj_credit_scores.append(turn_scores)
                traj_credit_components.append(credit_components)
            else:
                empty_len = len(traj_operations_history[i])
                traj_credit_scores.append(np.zeros(empty_len, dtype=np.float32))
                traj_credit_components.append({
                    'op_sum_scores': np.zeros(empty_len, dtype=np.float32),
                    'op_counts': np.zeros(empty_len, dtype=np.float32),
                    'intask_decay_scores': np.zeros(empty_len, dtype=np.float32),
                    'group1_base_scores': np.zeros(empty_len, dtype=np.float32),
                    'group2_base_scores': np.zeros(empty_len, dtype=np.float32),
                    'turn_scores': np.zeros(empty_len, dtype=np.float32),
                })

        for i in range(batch_size):
            credit_scores = traj_credit_scores[i]
            credit_components = traj_credit_components[i]
            assert len(credit_scores) == len(total_batch_list[i]), \
                f"Length mismatch for sample {i}: credit_scores={len(credit_scores)}, total_batch_list={len(total_batch_list[i])}, " \
                f"traj_operations_history={len(traj_operations_history[i])}, traj_is_answer_turn={len(traj_is_answer_turn[i])}"
            for step_idx, step_data in enumerate(total_batch_list[i]):
                step_data['task_graph_credit_scores'] = credit_scores[step_idx]
                step_data['task_graph_op_sum_scores'] = credit_components['op_sum_scores'][step_idx]
                step_data['task_graph_op_num'] = credit_components['op_counts'][step_idx]
                step_data['intask_decay_scores'] = credit_components['intask_decay_scores'][step_idx]
                step_data['functional_group1_base_scores'] = credit_components['group1_base_scores'][step_idx]
                step_data['functional_group2_base_scores'] = credit_components['group2_base_scores'][step_idx]
                # step_data['simple_credit_scores'] = credit_scores[step_idx]

        # ============================================================
        # ============================================================
        # ============================================================

        # ============================================================
        # ============================================================
        traj_time_credit_scores = self._compute_time_based_credit_scores(
            batch_size=batch_size,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            total_batch_list=total_batch_list,
            max_turn=self.config.env.max_steps,
            alpha=0.1,
            k=0.8
        )

        for i in range(batch_size):
            time_credit_scores = traj_time_credit_scores[i]
            assert len(time_credit_scores) == len(total_batch_list[i]), \
                f"Length mismatch for sample {i}: time_credit_scores={len(time_credit_scores)}, total_batch_list={len(total_batch_list[i])}"
            for step_idx, step_data in enumerate(total_batch_list[i]):
                step_data['time_based_credit_scores'] = time_credit_scores[step_idx]
                step_data['is_answer_turn'] = traj_is_answer_turn[i][step_idx]
                step_data['operations_history'] = traj_operations_history[i]
                step_data['tasks_state'] = traj_tasks_state[i]
        # ============================================================

        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards,
                    episode_lengths=episode_lengths,
                    )
        success['stop_next_turn_count'] = stop_next_turn_counts
        success['stop_next_turn_ratio'] = (stop_next_turn_counts > 0).astype(np.float32)

        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings

    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(batch_list=batch_list, 
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                tool_callings=tool_callings, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
            
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling   
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
        )
        
        return gen_batch_output