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

from typing import List, Optional, Tuple
import re


def _strict_action_format_check(text: str) -> bool:
    pattern = r'^<think>(.*?)</think>\s*<action>(.*?)</action>$'
    match = re.fullmatch(pattern, text, re.DOTALL)
    if not match:
        return False
    if text.count('<think>') != 1 or text.count('</think>') != 1:
        return False
    if text.count('<action>') != 1 or text.count('</action>') != 1:
        return False
    return True


def webshop_projection(
    actions: List[str],
    action_pools: Optional[List[List[str]]] = None,
) -> Tuple[List[str], List[int], List[int]]:
    """Parse first-stage WebShop outputs into concrete actions, format validity, and action validity."""

    projected_actions = list(actions)
    format_valids = [0] * len(actions)
    action_valids = [0] * len(actions)

    for i, original_str in enumerate(actions):
        response = (original_str or "").strip()
        lowered = response.lower()
        canonical_pool = action_pools[i] if action_pools is not None else []
        lowered_pool = [a.lower() for a in canonical_pool]

        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = lowered.find(start_tag)
        end_idx = lowered.find(end_tag)

        extracted_action = ""
        if start_idx != -1 and end_idx != -1 and end_idx >= start_idx + len(start_tag):
            extracted_action = response[start_idx + len(start_tag):end_idx].strip()

        is_format_valid = _strict_action_format_check(lowered)
        if re.search(r'[\u4e00-\u9fff]', response):
            is_format_valid = False
        if not extracted_action:
            is_format_valid = False

        extracted_lower = extracted_action.lower()
        is_action_valid = False
        if extracted_lower:
            if canonical_pool:
                if extracted_lower in lowered_pool:
                    is_action_valid = True
                    extracted_action = canonical_pool[lowered_pool.index(extracted_lower)]
                elif extracted_lower.startswith("search[") and extracted_lower.endswith("]"):
                    has_search = any(a.startswith("search[") for a in lowered_pool)
                    query = extracted_lower[len("search["):-1].strip()
                    is_action_valid = has_search and len(query) > 0
            else:
                is_action_valid = (
                    (extracted_lower.startswith("search[") and extracted_lower.endswith("]"))
                    or (extracted_lower.startswith("click[") and extracted_lower.endswith("]"))
                )

        projected_actions[i] = extracted_action.lower() if extracted_action else ""
        format_valids[i] = int(is_format_valid)
        action_valids[i] = int(is_action_valid)

    return projected_actions, format_valids, action_valids
