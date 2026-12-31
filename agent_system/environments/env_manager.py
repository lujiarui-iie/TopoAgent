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

from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory, SearchMemory
from omegaconf import OmegaConf

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class SearchEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for SearchEnv.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SearchMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs), questions=obs)

        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        self.memory.store({
            "plan_state": [None] * len(next_obs),
            "search": actions,
            "information": next_obs,
            "summary": [None] * len(next_obs),
        })

        for i, info in enumerate(infos):
            info["is_format_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_obs, rewards, dones, infos

    def update_working_memory(self, summaries: List[str]):
        """Update the reflective working summary for the latest interaction step."""
        if self.memory.batch_size != len(summaries):
             raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(summaries)}")

        self.memory.update_last_step({
            "summary": summaries
        })

        # Mirror _plan_state pattern: maintain a separate tracking list
        if self.memory._working_memory is not None:
            assert len(self.memory._working_memory) == len(summaries)
            for i in range(len(self.memory._working_memory)):
                self.memory._working_memory[i].append(
                    summaries[i] if summaries[i] is not None else ''
                )
    
    def update_plan_state(self, plan_states: List[str]):
        if self.memory.batch_size != len(plan_states):
             raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(plan_states)}")

        self.memory.update_last_step({
            "plan_state": plan_states
        })
        
        assert len(self.memory._plan_state) == len(plan_states)

        for i in range(len(self.memory._plan_state)):
            self.memory._plan_state[i].append(plan_states[i])

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False
    ) -> List[str]:
        postprocess_text_obs: List[str] = []

        if not init and self.config.env.history_length > 0:
            _, memory_ctx, _ = self.memory.fetch(
                self.config.env.history_length,
                obs_key="information",
                action_key="search",
                summary_key="summary"
            )
        plan_state_ctx = self.memory.fetch_plan_state()

        for i in range(len(text_obs)):
            if init or self.config.env.history_length <= 0:
                obs_i = SEARCH_TEMPLATE_NO_PYTHON_NO_HIS.format(
                    task_description=self.tasks[i],
                    plan_state=plan_state_ctx[i],
                    plan_state_format_desc=plan_state_format_desc,
                    candidate_operations=candidate_operations,
                    max_turns=self.config.env.max_steps
                )
            else:
                obs_i = SEARCH_TEMPLATE_NO_PYTHON.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    plan_state=plan_state_ctx[i],
                    plan_state_format_desc=plan_state_format_desc,
                    history=memory_ctx[i],
                    candidate_operations=candidate_operations,
                    max_turns=self.config.env.max_steps
                )
            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask
            

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for ALFWorld, modeled after SearchEnvironmentManager.
    Uses SimpleMemory with plan_state support.
    Fields: "action" (instead of "search"), "observation" (instead of "information").
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        # Reset memory with plan_state support (questions enables plan_state tracking)
        self.memory.reset(batch_size=len(text_obs), questions=self.tasks)

        # Cache admissible commands for single-arg build_text_obs calls from rollout loop
        self._last_admissible_commands = self.envs.get_admissible_commands

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        return {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}, infos

    def step(self, text_actions: List[str]):
        actions, format_valids, action_valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)

        self.memory.store({
            "plan_state": [None] * len(text_obs),
            "action": actions,
            "observation": text_obs,
            "summary": [None] * len(text_obs),
        })
        self.pre_text_obs = text_obs

        # Cache admissible commands for build_text_obs
        self._last_admissible_commands = self.envs.get_admissible_commands

        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        for i, info in enumerate(infos):
            info["is_format_valid"] = to_numpy(format_valids[i])
            info["is_action_valid"] = to_numpy(action_valids[i])
            info["executed_action"] = actions[i]

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        # Return flat text list (matching Search interface for rollout loop)
        return text_obs, rewards, dones, infos

    def update_working_memory(self, summaries: List[str]):
        """Update the reflective working summary for the latest interaction step."""
        if self.memory.batch_size != len(summaries):
            raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(summaries)}")

        self.memory.update_last_step({
            "summary": summaries
        })

        # Mirror _plan_state pattern: maintain a separate tracking list
        if self.memory._working_memory is not None:
            assert len(self.memory._working_memory) == len(summaries)
            for i in range(len(self.memory._working_memory)):
                self.memory._working_memory[i].append(
                    summaries[i] if summaries[i] is not None else ''
                )

    def update_plan_state(self, plan_states: List[str]):
        if self.memory.batch_size != len(plan_states):
            raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(plan_states)}")

        self.memory.update_last_step({
            "plan_state": plan_states
        })

        assert len(self.memory._plan_state) == len(plan_states)

        for i in range(len(self.memory._plan_state)):
            self.memory._plan_state[i].append(plan_states[i])

    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]] = None, init: bool = False) -> List[str]:
        """
        Build text observation using ALFWorld prompt templates.
        When called from rollout loop with only text_obs, uses cached admissible_actions.
        """
        if admissible_actions is None:
            admissible_actions = self._last_admissible_commands

        postprocess_text_obs = []

        if not init and self.config.env.history_length > 0:
            _, memory_ctx, _ = self.memory.fetch(
                self.config.env.history_length,
                obs_key="observation",
                action_key="action",
                summary_key="summary"
            )
        plan_state_ctx = self.memory.fetch_plan_state()

        for i in range(len(text_obs)):
            if init:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    max_turns=self.config.env.max_steps,
                    current_observation=text_obs[i],
                    plan_state=plan_state_ctx[i],
                    candidate_operations=alfworld_candidate_operations,
                )
            else:
                reformatted_admissible_actions = "\n ".join(
                    f"'{s}'" for s in admissible_actions[i] if s != 'help'
                )
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    max_turns=self.config.env.max_steps,
                    plan_state=plan_state_ctx[i],
                    history=memory_ctx[i],
                    admissible_actions=reformatted_admissible_actions,
                    candidate_operations=alfworld_candidate_operations,
                )

            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class WebshopEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for WebShop with endogenous hierarchical memory (plan state + reflective summary).
    Mirrors AlfWorldEnvironmentManager for unified interactive multi-turn rollout.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory(default_plan_state_template=webshop_default_plan_state)
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset()
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)
        self.pre_text_obs = obs

        self.memory.reset(batch_size=len(infos), questions=self.tasks)
        self._last_admissible_commands = [
            self.format_avail_actions(info["available_actions"]) for info in infos
        ]

        observations = {
            "text": self.build_text_obs(obs, infos, init=True),
            "image": None,
            "anchor": obs.copy(),
        }
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, format_valids, action_valids = self.projection_f(
            text_actions, self._last_admissible_commands
        )
        next_obs, rewards, dones, infos = self.envs.step(actions)
        next_obs = self.format_obs(next_obs)

        self.memory.store({
            "plan_state": [None] * len(next_obs),
            "action": actions,
            "observation": next_obs,
            "summary": [None] * len(next_obs),
        })
        self.pre_text_obs = next_obs
        self._last_admissible_commands = [
            self.format_avail_actions(info["available_actions"]) for info in infos
        ]

        for i, info in enumerate(infos):
            info["is_format_valid"] = to_numpy(format_valids[i])
            info["is_action_valid"] = to_numpy(action_valids[i])
            info["executed_action"] = actions[i]

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_obs, rewards, dones, infos

    def update_working_memory(self, summaries: List[str]):
        """Update the reflective working summary for the latest interaction step."""
        if self.memory.batch_size != len(summaries):
            raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(summaries)}")

        self.memory.update_last_step({"summary": summaries})

        if self.memory._working_memory is not None:
            assert len(self.memory._working_memory) == len(summaries)
            for i in range(len(self.memory._working_memory)):
                self.memory._working_memory[i].append(
                    summaries[i] if summaries[i] is not None else ""
                )

    def update_plan_state(self, plan_states: List[str]):
        """Update the structured plan state for the latest interaction step."""
        if self.memory.batch_size != len(plan_states):
            raise ValueError(f"Batch size mismatch: memory expects {self.memory.batch_size}, got {len(plan_states)}")

        self.memory.update_last_step({"plan_state": plan_states})

        assert len(self.memory._plan_state) == len(plan_states)
        for i in range(len(self.memory._plan_state)):
            self.memory._plan_state[i].append(plan_states[i])

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            assert parts[1] == "Instruction:"
            tasks.append(parts[2])
        return tasks

    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index + 1:])
            except Exception:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs

    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions

    def build_text_obs(
        self,
        text_obs: List[str],
        infos: List[Dict[str, Any]] = None,
        init: bool = False,
    ) -> List[str]:
        """Build text observation using WebShop TopoAgent templates."""
        if infos is not None:
            admissible_actions = [
                self.format_avail_actions(info["available_actions"]) for info in infos
            ]
        else:
            admissible_actions = self._last_admissible_commands

        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            _, memory_ctx, _ = self.memory.fetch(
                self.config.env.history_length,
                obs_key="observation",
                action_key="action",
                summary_key="summary",
            )
        plan_state_ctx = self.memory.fetch_plan_state()

        for i in range(len(text_obs)):
            if init:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    max_turns=self.config.env.max_steps,
                    plan_state=plan_state_ctx[i],
                    current_observation=text_obs[i],
                    candidate_operations=webshop_candidate_operations,
                )
            else:
                reformatted_admissible_actions = "\n ".join(
                    f"'{s}'" for s in admissible_actions[i]
                )
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    max_turns=self.config.env.max_steps,
                    plan_state=plan_state_ctx[i],
                    history=memory_ctx[i],
                    admissible_actions=reformatted_admissible_actions,
                    candidate_operations=webshop_candidate_operations,
                )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)
                return

def make_envs(config):
    """
    Create enviroments 
    """ 
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "search" in config.env.env_name.lower():
        from agent_system.environments.env_package.search import build_search_envs, search_projection
        _envs = build_search_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_search_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(search_projection)
        envs = SearchEnvironmentManager(_envs, projection_f, config)
        val_envs = SearchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': config.env.alfworld.eval_dataset, # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        if config.env.webshop.use_small:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle_1000.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2_1000.json')
        else:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2.json')
        env_kwargs = {
                    'observation_mode': 'text', 
                    'num_products': None, 
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path
                    }
        _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1) # wait for the envs to be ready
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)