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

from agent_system.environments.prompts import *

from typing import List, Dict, Any, Tuple
from .base import BaseMemory

class SimpleMemory(BaseMemory):
    """
    Memory manager: responsible for storing & fetching per‑environment history records.
    Supports plan_state tracking for task graph management.
    """
    def __init__(self, default_plan_state_template: str = None):
        self._data = None
        self._plan_state = None
        self._working_memory = None  # separate tracking list for summary, mirrors _plan_state
        self.keys = None
        self.batch_size = 0

        self._plan_state_key = "plan_state"
        self._default_plan_state = (
            default_plan_state_template
            if default_plan_state_template is not None
            else alfworld_default_plan_state
        )

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def is_default_plan_state(self, plan_state: str) -> bool:
        """
        Check if the given plan_state matches the default template.
        Returns True if plan_state is still the default (empty) template.
        """
        normalized = plan_state.strip().replace('\t', '').replace('\n', '').replace(' ', '')
        default_normalized = self._default_plan_state.strip().replace('\t', '').replace('\n', '').replace(' ', '')
        return normalized == default_normalized

    def reset(self, batch_size: int, questions: List[str] = None):
        if self._data is not None:
            self._data.clear()
        if questions is not None:
            self._plan_state = [[self._default_plan_state] for _ in range(batch_size)]
        else:
            self._plan_state = None
        self._working_memory = [[''] for _ in range(batch_size)]  # init with empty summary
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data
                (e.g., 'text_obs', 'action'), and each value is a list of
                length `batch_size`, containing the data for each environment.
        """
        if self._plan_state is not None:
            assert self._plan_state_key in record, f"Record must contain the key '{self._plan_state_key}'"

        if self.keys is None:
            self.keys = list(record.keys())
        assert set(self.keys) == set(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
        summary_key: str = None,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length: Maximum number of past steps to retrieve per environment.
            obs_key: Key for observation in stored records.
            action_key: Key for action in stored records.
            summary_key: Key for summary in stored records. If provided, returns 3-tuple.
        Returns:
            If summary_key is None: (memory_contexts, valid_lengths)
            If summary_key is provided: (plan_states, memory_contexts, valid_lengths)
        """
        plan_states, memory_contexts, valid_lengths = [], [], []

        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                act = rec[action_key]
                obs = rec[obs_key]

                if summary_key is not None:
                    smy = rec[summary_key]
                    lines.append(
                        f"<summary>{smy}</summary>"
                    )
                else:
                    lines.append(
                        f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                    )

            if summary_key is not None and len(recent) > 0:
                pln = rec[self._plan_state_key]
                if "Plan State" not in pln:
                    plan_states.append(f'Plan State {step_num}: {pln}')
                else:
                    plan_states.append(pln)
            elif summary_key is not None:
                plan_states.append("")

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        if summary_key is not None:
            return plan_states, memory_contexts, valid_lengths
        return memory_contexts, valid_lengths

    def fetch_plan_state(self, step=None) -> List[str]:
        """
        Fetch the latest plan state for each environment instance.
        """
        if self._plan_state is None:
            return [""] * self.batch_size
        if step is None:
            return [self._plan_state[env_idx][-1] for env_idx in range(self.batch_size)]
        else:
            return [f"Plan State {step}: {self._plan_state[env_idx][-1]}" for env_idx in range(self.batch_size)]

    def fetch_working_memory(self) -> List[str]:
        """
        Fetch the latest working memory (summary) for each environment instance.
        Mirrors fetch_plan_state() pattern to avoid reading from _data[-1]
        which may contain a None summary from a freshly appended step record.
        """
        if self._working_memory is None:
            return [''] * self.batch_size
        return [self._working_memory[env_idx][-1] for env_idx in range(self.batch_size)]

    def update_last_step(self, updates: Dict[str, List[Any]]):
        """Update specific fields of the latest stored step (e.g., summary or plan_state)."""
        assert self.keys is not None, "Memory is empty or not initialized via store()"

        for k in updates.keys():
            assert k in self.keys, f"Key '{k}' is not a valid memory key (valid keys: {self.keys})"

        for env_idx in range(self.batch_size):
            if len(self._data[env_idx]) > 0:
                last_record = self._data[env_idx][-1]
                for key, values_list in updates.items():
                    last_record[key] = values_list[env_idx] if values_list[env_idx] is not None else ""
    

class SearchMemory(BaseMemory):
    """
    Memory manager for search tasks: responsible for storing & fetching
    """
    def __init__(self):
        self._data = None
        self._plan_state = None
        self._working_memory = None  # separate tracking list for summary, mirrors _plan_state
        self.keys = None
        self.batch_size = 0

        self._plan_state_key = "plan_state"
        self._default_plan_state = default_plan_state # Can be set to some default XML structure if needed

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        assert len(self._data) == len(self._plan_state)
        return self._data[idx]

    def is_default_plan_state(self, plan_state: str) -> bool:
        """
        Check if the given plan_state matches the default template.
        Returns True if plan_state is still the default (empty) template.
        """
        # Normalize whitespace for comparison
        normalized = plan_state.strip().replace('\t', '').replace('\n', '').replace(' ', '')
        default_normalized = default_plan_state.strip().replace('\t', '').replace('\n', '').replace(' ', '')
        return normalized == default_normalized

    def reset(self, batch_size: int, questions: List[str]):
        if self._data is not None:
            self._data.clear()
        self._plan_state = [[self._default_plan_state.format(task_description=questions[i])] for i in range(batch_size)]
        self._working_memory = [[''] for _ in range(batch_size)]  # init with empty summary
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'action', 'text_obs', 'summary'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        assert self._plan_state_key in record, f"Record must contain the key '{self._plan_state_key}'"
        
        """
        if self.keys is None:
            self.keys = [k for k in record.keys() if k != self._plan_state_key] # Exclude plan_state key
        assert set(self.keys) == set(record.keys()) - {self._plan_state_key}  # Exclude plan_state key
        """
        if self.keys is None:
            self.keys = list(record.keys()) # Include plan_state key
        assert set(self.keys) == set(record.keys())  # Include plan_state key

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})
        # for env_idx in range(self.batch_size):
        #     self._plan_state[env_idx].append(record[self._plan_state_key][env_idx])

    def fetch(
        self,
        history_length: int,
        obs_key: str,
        action_key: str,
        summary_key: str,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
            summary_key (str):
                The key name used to access the summary in stored records.
                For example: "summary" or "Summary".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        plan_states, memory_contexts, valid_lengths = [], [], []

        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                pln = rec[self._plan_state_key]
                act = rec[action_key]
                obs = rec[obs_key]
                smy = rec[summary_key]
                lines.append(
                    f"<summary>{smy}</summary>"
                )
            # Avoid duplicating the "Plan State" prefix
            if "Plan State" not in pln:
                plan_states.append(f'Plan State {step_num}: {pln}')
            else:
                plan_states.append(pln)
            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return plan_states, memory_contexts, valid_lengths

    def fetch_plan_state(self, step=None) -> List[str]:
        """
        Fetch the latest plan state for each environment instance.
        """
        if step is None:
            return [self._plan_state[env_idx][-1] for env_idx in range(self.batch_size)]
        else:
            return [f"Plan State {step}: {self._plan_state[env_idx][-1]}" for env_idx in range(self.batch_size)]

    def fetch_working_memory(self) -> List[str]:
        """
        Fetch the latest working memory (summary) for each environment instance.
        Mirrors fetch_plan_state() pattern.
        """
        if self._working_memory is None:
            return [''] * self.batch_size
        return [self._working_memory[env_idx][-1] for env_idx in range(self.batch_size)]

    def update_last_step(self, updates: Dict[str, List[Any]]):
        """
        Update specific fields of the most recent step record for each environment instance
        (e.g., populating summary or plan_state after step()).
        """
        assert self.keys is not None, "Memory is empty or not initialized via store()"

        for k in updates.keys():
            assert k in self.keys, f"Key '{k}' is not a valid memory key (valid keys: {self.keys})"

        for env_idx in range(self.batch_size):
            if len(self._data[env_idx]) > 0:
                last_record = self._data[env_idx][-1]
                for key, values_list in updates.items():
                    last_record[key] = values_list[env_idx] if values_list[env_idx] is not None else ""