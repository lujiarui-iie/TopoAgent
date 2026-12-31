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
from typing import List, Tuple


def _postprocess_action(action: str) -> str:
    """Trim everything after the first closing </search> or </answer> tag."""
    if "</search>" in action:
        return action.split("</search>", 1)[0] + "</search>"
    if "</answer>" in action:
        return action.split("</answer>", 1)[0] + "</answer>"
    return action


def strict_format_check(text: str) -> bool:
    """Verify strict Phase-1 search/answer XML structure."""
    tag = "think" if "<think>" in text else "reason"
    pattern = rf"^<{tag}>(.*?)</{tag}>\s*(?:<answer>(.*?)</answer>|<search>(.*?)</search>)$"

    match = re.fullmatch(pattern, text, re.DOTALL | re.VERBOSE)
    if not match:
        return False

    if "<search>" in text:
        if text.count("<search>") != 1 or text.count("</search>") != 1:
            return False

    if "<answer>" in text:
        if text.count("<answer>") != 1 or text.count("</answer>") != 1:
            return False

    if text.count(f"<{tag}>") != 1 or text.count(f"</{tag}>") != 1:
        return False

    return True


def search_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project a list of LLM actions into (results, valids)."""
    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    re_search_block = re.compile(r"<search>(.*?)</search>", re.IGNORECASE | re.DOTALL)
    re_answer_block = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)

    for i, action in enumerate(actions):
        if not strict_format_check(action):
            valids[i] = 0

        m = re_search_block.search(action)
        if m:
            results.append(f"<search>{m.group(1).strip()}</search>")
        else:
            m = re_answer_block.search(action)
            if m:
                results.append(f"<answer>{m.group(1).strip()}</answer>")
            else:
                results.append("")
                valids[i] = 0

    return results, valids
