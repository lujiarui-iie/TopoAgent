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
import json
import demjson3
import numpy as np
import random
from typing import List, Tuple, Dict, Optional
import math
from PIL import Image
from verl import DataProto

import xml.etree.ElementTree as ET
import ast
from typing import List, Optional, Dict, Any, Tuple

def to_list_of_dict(batch: DataProto) -> list[dict]:
    tensors = batch.batch
    non_tensor = batch.non_tensor_batch
    batch_size = len(tensors['input_ids'])
    save_list = []
    for bs in range(batch_size):
        save_dict = dict()
        for key, val in tensors.items():
            save_dict[key] = val[bs]
        for key, val in non_tensor.items():
            save_dict[key] = val[bs]
        save_list.append(save_dict)
    return save_list


def torch_to_numpy(tensor, is_object=False):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu().numpy()
    elif isinstance(tensor, np.ndarray):
        pass
    else:
        raise ValueError(f"Unsupported type: {type(tensor)})")

    if is_object:
        tensor = tensor.astype(object)
    return tensor

def numpy_to_torch(array, device):
    if isinstance(array, np.ndarray):
        array = torch.from_numpy(array).to(device)
    elif isinstance(array, torch.Tensor):
        array = array.to(device)
    else:
        raise ValueError(f"Unsupported type: {type(array)})")
    return array


def process_image(image, max_pixels: int = 2048 * 2048, min_pixels: int = 256 * 256):
    if isinstance(image, torch.Tensor):
        image = torch_to_numpy(image)
    if image.max() < 1:
        image = image * 255.0
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    image = Image.fromarray(image)

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != 'RGB':
        image = image.convert('RGB')

    return image


def adjust_batch(config, data: DataProto, mode="copy") -> DataProto:
    world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
    size_divisor_ref = config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu * world_size
    size_divisor_rollout = config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu * world_size
    if "multi_modal_inputs" in data.non_tensor_batch:
        size_divisor_actor = config.actor_rollout_ref.actor.ppo_mini_batch_size
    else:
        size_divisor_actor = config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu * world_size
    size_divisor = np.lcm.reduce(np.array([size_divisor_ref, size_divisor_rollout, size_divisor_actor])).item()

    # check if the batch size is divisible by the dp size, if not, delete the last few samples to make it divisible
    bs = len(data)
    remainder = bs % size_divisor
    if remainder == 0:
        return data
    
    if mode == "delete":
        # Generate indices to remove, rather than indices to keep
        remove_indices = np.random.choice(bs, remainder, replace=False)
        # Sort remove_indices to maintain stability when deleting
        remove_indices = np.sort(remove_indices)
        
        # Create a boolean mask for elements to keep
        keep_mask = np.ones(bs, dtype=bool)
        keep_mask[remove_indices] = False

        keep_mask_tensor = torch.tensor(keep_mask, dtype=torch.bool, device=data.batch['input_ids'].device)
        # Apply the mask to keep elements in their original order
        tensor_data = data.batch[keep_mask_tensor]
        non_tensor_data = {key: val[keep_mask] for key, val in data.non_tensor_batch.items()}
        adjusted_batch = DataProto(batch=tensor_data, non_tensor_batch=non_tensor_data, meta_info=data.meta_info)
        del data
    elif mode == "copy":
        to_add = size_divisor - remainder
        dup_indices = np.random.choice(bs, to_add, replace=False)
        dup_proto = data.select_idxs(dup_indices)

        adjusted_batch = DataProto.concat([data, dup_proto])
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    adjusted_input_ids_dtype = adjusted_batch.batch['input_ids'].dtype
    if adjusted_input_ids_dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"[dtype-debug][adjust-batch-return] unexpected input_ids dtype: {adjusted_input_ids_dtype}, "
            f"attention_mask={adjusted_batch.batch['attention_mask'].dtype}, "
            f"position_ids={adjusted_batch.batch['position_ids'].dtype}, "
            f"batch_keys={list(adjusted_batch.batch.keys())}"
        )

    return adjusted_batch


def filter_group_data(batch_list : List[Dict],
                        episode_rewards: np.ndarray,
                        episode_lengths: np.ndarray,
                        success: Dict[str, np.ndarray],
                        traj_uid: np.ndarray,
                        tool_callings: np.ndarray,
                        config,
                        last_try: bool = False,
                        ):
    """
    Dynamic Sampling:
    Over-sample and filter out episode group in which all episodes have the same rewards.
    Adopted from DAPO (https://arxiv.org/abs/2503.14476)
    """
    if last_try:
        return batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings
    
    batch_size = config.data.train_batch_size
    group_n = config.env.rollout.n
    if group_n <= 1:
        print("Warning: group_n <= 1, no need to adopt dynamic sampling")

    # Handle each group
    keep_indices = np.array([], dtype=np.int64)
    for i in range(batch_size):
        # Get the indices of the current group
        group_indices = np.arange(i * group_n, (i + 1) * group_n)
        group_rewards = episode_rewards[group_indices]

        # check if all group_traj_uid are the same
        for index in group_indices:
            assert batch_list[index][0]['uid'] == batch_list[group_indices[0]][0]['uid']

        # Check if all rewards in the group are the same
        if not np.all(group_rewards == group_rewards[0]):
            # If so, keep the entire group, otherwise, remove it
            keep_indices = np.concatenate((keep_indices, group_indices))
    
    # Filter the batch_list, episode_rewards, episode_lengths, success, and tool_callings based on the keep_indices
    success = {
        key: value[keep_indices]
        for key, value in success.items()
        if len(value) == len(batch_list)
    }
    batch_list = [batch_list[i] for i in keep_indices]
    episode_rewards = episode_rewards[keep_indices]
    episode_lengths = episode_lengths[keep_indices]
    # success = {key: value[keep_indices] for key, value in success.items()}
    traj_uid = traj_uid[keep_indices]
    tool_callings = tool_callings[keep_indices]

    return batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings

def extract_tag_content(text: str, tag_name: str) -> Optional[str]:
    # Args:
    # Returns:
    
    text = text.strip()
    escaped_tag = re.escape(tag_name)
    pattern = f'(<{escaped_tag}>.*?</{escaped_tag}>)'
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1) if match else None

def extract_multiple_tags(text: str, tag_names: List[str]) -> Tuple[Optional[str], ...]:
    text = text.strip()
    results = []
    for tag in tag_names:
        escaped = re.escape(tag)
        pattern = f'(<{escaped}>.*?</{escaped}>)'
        match = re.search(pattern, text, re.DOTALL)
        results.append(match.group(1) if match else None)
    return tuple(results)

def extract_standard_functions(doc_text: str) -> dict:
    schema = {}

    json_pattern = re.compile(
        r'-\s*JSON\s+Usage:\s*\{\s*"function"\s*:\s*"([^"]+)"\s*,\s*"args"\s*:\s*\{([^}]+)\}\s*\}',
        re.IGNORECASE
    )

    for match in json_pattern.finditer(doc_text):
        func_name = match.group(1)
        args_str = match.group(2)

        param_pattern = re.compile(r'"([^"]+)"\s*:\s*(?:<([^>]+)>|"<([^>]+)>"|(\[[^\]]+\]))')

        params_info = {}
        param_order = []

        for param_match in param_pattern.finditer(args_str):
            param_name = param_match.group(1)
            type_str = param_match.group(2) or param_match.group(3) or param_match.group(4)

            if type_str:
                type_str = type_str.strip()
                if "list" in type_str.lower():
                    inner_type_match = re.search(r'(\w+)\s+list', type_str, re.IGNORECASE)
                    if inner_type_match:
                        inner_type = inner_type_match.group(1)
                        type_str = f"list[{inner_type}]"
                    else:
                        type_str = "list"

                params_info[param_name] = type_str
                param_order.append(param_name)

        if params_info:
            schema[func_name] = {
                "params": params_info,
                "order": param_order
            }

    if schema:
        return schema

    func_pattern = re.compile(r'^\s*(?:-|\d+\.)\s*([a-zA-Z_]\w*\(.*\))', re.MULTILINE)

    for match in func_pattern.finditer(doc_text):
        raw_signature = match.group(1)

        dummy_code = f"def {raw_signature}: pass"

        try:
            tree = ast.parse(dummy_code)
            func_def = tree.body[0] # FunctionDef node
            func_name = func_def.name

            params_info = {}
            param_order = []

            for arg in func_def.args.args:
                arg_name = arg.arg
                type_annotation = "Any"

                if arg.annotation:
                    type_annotation = ast.unparse(arg.annotation)

                params_info[arg_name] = type_annotation
                param_order.append(arg_name)

            schema[func_name] = {
                "params": params_info,
                "order": param_order
            }

        except SyntaxError:
            print(f"[Warning] Skipping non-standard signature: {raw_signature}")
            continue

    return schema

def _check_type_match(value, type_str: str) -> bool:
    type_map = {
        "int": int, "str": str, "bool": bool, 
        "float": float, "list": list, "dict": dict
    }
    
    if type_str in type_map:
        return isinstance(value, type_map[type_str])
    
    if type_str.startswith("list["):
        if not isinstance(value, list):
            return False
        inner_type = type_str[5:-1] 
        return all(_check_type_match(item, inner_type) for item in value)
    
    if type_str.startswith("dict"):
        return isinstance(value, dict)

    return True

def robust_parse_to_python(text: str, schema: dict) -> str:
    all_funcs = "|".join(re.escape(k) for k in schema.keys())
    block_pattern = rf"(?:<|\b)({all_funcs})\b[\s\(]*([\s\S]*?)(?=/>|>|\)|$)"
    
    kv_pattern = re.compile(
        r'(\w+)\s*=\s*('
        r'"{3}[\s\S]*?"{3}|'
        r'\'\'\'[\s\S]*?\'\'\'|'
        r'"[\s\S]*?"|'
        r"\'[\s\S]*?\'|"
        r'\[[\s\S]*?\]|'
        r'[^,\s>]+'
        r')'
    )

    results = []

    for match in re.finditer(block_pattern, text):
        func_name = match.group(1)
        args_block = match.group(2)
        
        kv_pairs = kv_pattern.findall(args_block)
        raw_args = {k: v.strip() for k, v in kv_pairs}
        
        target_schema = schema[func_name]
        formatted_args = []

        for arg_name in target_schema["order"]:
            if arg_name not in raw_args:
                continue
            
            val = raw_args[arg_name]
            expected_type = target_schema["params"].get(arg_name, "str").lower()
            
            try:
                parsed_val = ast.literal_eval(val)
            except:
                parsed_val = val.strip("'\"")

            processed_val = ""

            if "list" in expected_type:
                if isinstance(parsed_val, list):
                    processed_val = str(parsed_val)
                elif isinstance(parsed_val, (int, str)):
                    s_val = str(parsed_val).strip("[]\"' ")
                    if s_val == "":
                        processed_val = "[]"
                    else:
                        parts = [p.strip() for p in s_val.split(",") if p.strip()]
                        processed_val = f"[{', '.join(parts)}]"
                else:
                    processed_val = "[]"

            elif "int" in expected_type:
                try:
                    if isinstance(parsed_val, str):
                        nums = re.findall(r'-?\d+', parsed_val)
                        processed_val = str(int(nums[0])) if nums else "0"
                    else:
                        processed_val = str(int(parsed_val))
                except:
                    processed_val = "0"

            else:
                processed_val = repr(str(parsed_val))

            formatted_args.append(f"{arg_name}={processed_val}")
        
        results.append(f"{func_name}({', '.join(formatted_args)})")

    return "\n".join(results)

def convert_xml_to_python_syntax(xml_text: str, schema: dict) -> str:
    cleaned_text = xml_text.replace("```xml", "").replace("```", "").strip()
    wrapped_xml = f"<root>{cleaned_text}</root>"
    
    converted_lines = []

    try:
        root = ET.fromstring(wrapped_xml)
    except ET.ParseError as e:
        print(f"[Warning] XML Parsing failed: {e}")
        print(xml_text)
        return xml_text

    for child in root:
        func_name = child.tag
        
        if func_name not in schema:
            continue
            
        target_params = schema[func_name]["params"] # expected types: {'id': 'int', 'val': 'str'}
        args_parts = []
        
        for key, val_str in child.attrib.items():
            expected_type = target_params.get(key, "Any")
            
            final_val_repr = f'"{val_str}"'
            
            if "int" in expected_type:
                if val_str.isdigit() or (val_str.startswith('-') and val_str[1:].isdigit()):
                    final_val_repr = val_str
            elif "list" in expected_type or "dict" in expected_type:
                try:
                    ast.literal_eval(val_str)
                    final_val_repr = val_str
                except:
                    pass
            elif "bool" in expected_type:
                if val_str.lower() == "true": final_val_repr = "True"
                if val_str.lower() == "false": final_val_repr = "False"

            
            args_parts.append(f"{key}={final_val_repr}")
        
        line = f"{func_name}({', '.join(args_parts)})"
        converted_lines.append(line)

    return "\n".join(converted_lines)

def is_xml_format(text: str) -> bool:
    text = text.strip()
    return len(text) > 1 and text.startswith("<") and text.endswith(">")

def preprocess_code_syntax(code_text: str) -> Tuple[str, bool]:
    pattern = r'("[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\')|([a-zA-Z_]\w*)\s*:(?!=)'

    syntax_error_msg = (
        "Invalid Syntax: Detected 'key: value' format in arguments. "
        "Python requires 'key=value'. Please correct the syntax."
    )
    was_fixed = False

    def replace_colon_with_equal(match):
        nonlocal was_fixed

        if match.group(1):
            return match.group(1)

        if match.group(2):
            was_fixed = True
            return f"{match.group(2)}="

        return match.group(0)

    corrected_code = re.sub(pattern, replace_colon_with_equal, code_text)

    return corrected_code, syntax_error_msg if was_fixed else None


def repair_operation_json_string(operation_text: str, schema: dict) -> str:
    """
    Schema-guided repair for JSON-list operation strings.

    Strategy:
    1. Split the full operation text by each "function" occurrence so every operation
       object is processed independently.
    2. Inside each operation chunk, locate the corresponding "args" section.
    3. Within that args text, roughly split by schema keys and only repair string-typed
       fields (e.g. result / description).
    4. For each string field, take the content between the leftmost and rightmost double
       quote, then re-encode with json.dumps so inner quotes/newlines/tabs are escaped.
    5. Stitch the repaired chunks back into the original operation string.

    If anything goes wrong, return the original text unchanged.
    """
    def _repair_single_operation_chunk(operation_chunk: str, func_name: str) -> str:
        if func_name not in schema:
            return operation_chunk

        args_match = re.search(r'"args"\s*:', operation_chunk)
        if not args_match:
            return operation_chunk

        repaired_args_text = operation_chunk[args_match.end():]
        arg_order = schema[func_name].get("order", [])
        arg_types = schema[func_name].get("params", {})

        key_positions = []
        for arg_name in arg_order:
            key_match = re.search(rf'"{re.escape(arg_name)}"\s*:', repaired_args_text)
            if key_match:
                key_positions.append((arg_name, key_match.start(), key_match.end()))

        if not key_positions:
            return operation_chunk

        key_positions.sort(key=lambda x: x[1])

        for idx in range(len(key_positions) - 1, -1, -1):
            arg_name, start_pos, marker_end = key_positions[idx]
            expected_type = str(arg_types.get(arg_name, "Any")).lower()
            if "str" not in expected_type:
                continue

            next_start = key_positions[idx + 1][1] if idx + 1 < len(key_positions) else len(repaired_args_text)
            value_chunk = repaired_args_text[marker_end:next_start]

            left_quote = value_chunk.find('"')
            right_quote = value_chunk.rfind('"')
            if left_quote == -1 or right_quote == -1 or right_quote <= left_quote:
                continue

            raw_string_content = value_chunk[left_quote + 1:right_quote]
            escaped_json_string = json.dumps(raw_string_content, ensure_ascii=False)
            repaired_value_chunk = value_chunk[:left_quote] + escaped_json_string + value_chunk[right_quote + 1:]

            repaired_args_text = repaired_args_text[:marker_end] + repaired_value_chunk + repaired_args_text[next_start:]

        return operation_chunk[:args_match.end()] + repaired_args_text

    function_pattern = re.compile(r'"function"\s*:\s*"([^"]+)"')
    function_matches = list(function_pattern.finditer(operation_text))
    if not function_matches:
        return operation_text

    repaired_parts = []
    repaired_parts.append(operation_text[:function_matches[0].start()])

    for idx, match in enumerate(function_matches):
        func_name = match.group(1)
        chunk_start = match.start()
        chunk_end = function_matches[idx + 1].start() if idx + 1 < len(function_matches) else len(operation_text)
        operation_chunk = operation_text[chunk_start:chunk_end]
        repaired_parts.append(_repair_single_operation_chunk(operation_chunk, func_name))

    return ''.join(repaired_parts)


def validate_function_call(input_text: str, schema: dict) -> dict:
    report = {
        "overall_valid": True,
        "call_reports": []
    }

    raw_input = input_text.strip()
    if not raw_input:
        return {
            "overall_valid": False,
            "call_reports": []
        }

    # Check if input is JSON list format first
    input_text_processed = None
    syntax_error_msg = None
    parsed_empty_json_list = False

    def _try_parse_json_list(json_text: str):
        json_data = None
        try:
            json_data = demjson3.decode(json_text)
        except Exception:
            json_data = json.loads(json_text)

        if not isinstance(json_data, list):
            raise ValueError("Top-level JSON must be a list")

        local_parsed_empty_json_list = len(json_data) == 0
        converted_lines = []

        for item in json_data:
            if not isinstance(item, dict):
                raise ValueError("JSON list items must be dictionaries")

            func_name = item.get("function")
            args_dict = item.get("args", {})

            if not isinstance(func_name, str):
                raise ValueError(f"Function name must be a string, got {type(func_name).__name__}: {func_name}")

            if not isinstance(args_dict, dict):
                raise ValueError(f"Function args must be a dict, got {type(args_dict).__name__}: {args_dict}")

            if func_name not in schema:
                raise ValueError(f"Unknown function: {func_name}")

            target_schema = schema[func_name]
            formatted_args = []

            for arg_name in target_schema["order"]:
                if arg_name in args_dict:
                    val = args_dict[arg_name]
                    formatted_args.append(f"{arg_name}={repr(val)}")

            converted_lines.append(f"{func_name}({', '.join(formatted_args)})")

        return "\n".join(converted_lines), local_parsed_empty_json_list

    try:
        input_text_processed, parsed_empty_json_list = _try_parse_json_list(raw_input)
        syntax_error_msg = None
    except (json.JSONDecodeError, ValueError, KeyError, TypeError, demjson3.JSONDecodeError):
        repaired_input = repair_operation_json_string(raw_input, schema)
        if repaired_input != raw_input:
            try:
                input_text_processed, parsed_empty_json_list = _try_parse_json_list(repaired_input)
                syntax_error_msg = None
            except (json.JSONDecodeError, ValueError, KeyError, TypeError, demjson3.JSONDecodeError):
                pass

    # If not JSON format, check XML or Python format
    if input_text_processed is None:
        if is_xml_format(input_text):
            # input_text_processed = convert_xml_to_python_syntax(input_text, schema)
            input_text_processed = robust_parse_to_python(input_text, schema)
            syntax_error_msg = (
                "Invalid Syntax: Detected XML tag format (e.g., <FUNC .../>). "
                "The system requires standard Python function calls (e.g., FUNC(arg=value)). "
            )
        else:
            input_text_processed, syntax_error_msg = preprocess_code_syntax(input_text)

    try:
        tree = ast.parse(input_text_processed)
    except SyntaxError as e:
        return {
            "overall_valid": False,
            "call_reports": [],
            "parse_error": f"Syntax error in input code: {e}"
        }

    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.append(node)

    calls.sort(key=lambda n: (getattr(n, 'lineno', 0), getattr(n, 'col_offset', 0)))

    for call_node in calls:
        call_report = {
            "function": None,
            "is_valid": True,
            "errors": [],
            "args": {},
            "lineno": getattr(call_node, 'lineno', -1)
        }

        if not isinstance(call_node.func, ast.Name):
            call_report["is_valid"] = False
            call_report["errors"].append("Complex function call (e.g. obj.method) is not supported.")
            report["call_reports"].append(call_report)
            continue

        func_name = call_node.func.id
        call_report["function"] = func_name

        if func_name not in schema:
            call_report["is_valid"] = False
            call_report["errors"].append(f"Operation '{func_name}' is not in the allowed schema.")
            report["call_reports"].append(call_report)
            continue

        func_schema = schema[func_name]
        param_defs = func_schema["params"]  # {"arg": "type"}
        param_order = func_schema["order"]  # ["arg1", "arg2"]

        call_args = {}
        provided_args = set()
        is_current_valid = True

        for idx, arg_val_node in enumerate(call_node.args):
            if idx >= len(param_order):
                is_current_valid = False
                call_report["errors"].append(f"Too many positional arguments (max {len(param_order)}).")
                break

            arg_name = param_order[idx]
            provided_args.add(arg_name)
            
            try:
                val = ast.literal_eval(arg_val_node)
                call_args[arg_name] = val
            except (ValueError, SyntaxError):
                is_current_valid = False
                call_report["errors"].append(
                    f"Positional arg #{idx+1} ('{arg_name}') must be a literal constant (got code expression)."
                )

        for keyword in call_node.keywords:
            arg_name = keyword.arg
            if arg_name is None: # **kwargs
                is_current_valid = False
                call_report["errors"].append("Argument unpacking (**kwargs) is not supported.")
                continue

            if arg_name not in param_defs:
                is_current_valid = False
                call_report["errors"].append(f"Unknown argument name: '{arg_name}'.")
                continue
            
            provided_args.add(arg_name)

            try:
                val = ast.literal_eval(keyword.value)
                call_args[arg_name] = val
            except (ValueError, SyntaxError, TypeError):
                is_current_valid = False
                call_report["errors"].append(
                    f"Keyword arg '{arg_name}' must be a literal constant."
                )

        missing = [arg for arg in param_order if arg not in provided_args]
        if missing:
            is_current_valid = False
            call_report["errors"].append(f"Missing required arguments: {', '.join(missing)}")

        if is_current_valid:
            for arg_name, arg_val in call_args.items():
                expected_type = param_defs.get(arg_name, "Any")
                if not _check_type_match(arg_val, expected_type):
                    is_current_valid = False
                    call_report["errors"].append(
                        f"Type mismatch for '{arg_name}': expected {expected_type}, got {type(arg_val).__name__}."
                    )

        call_report["is_valid"] = is_current_valid
        call_report["args"] = call_args if is_current_valid else {}
        report["call_reports"].append(call_report)
    
    if syntax_error_msg and report["call_reports"]:
        # syntax_error_msg = (
        #     "Invalid Syntax: Detected 'key: value' format in arguments. "
        #     "Python requires 'key=value'. Please correct the syntax."
        # )
        for cr in report["call_reports"]:
            cr["is_valid"] = False
            cr["errors"].insert(0, syntax_error_msg)

    report["overall_valid"] = all(cr["is_valid"] for cr in report["call_reports"]) and len(report["call_reports"]) > 0

    if not report["call_reports"]:
        report["overall_valid"] = parsed_empty_json_list
        # report["parse_error"] = "No valid function calls found."

    return report

def static_check_operation(operations: str, candidate_operations_text: Optional[str] = None):
    if candidate_operations_text is None:
        from agent_system.environments.prompts import candidate_operations
        candidate_operations_text = candidate_operations

    candidates = extract_standard_functions(candidate_operations_text)

    return validate_function_call(operations, candidates) # <=> report


def check_dynamic_operation_validity(plan_actions: Optional[List[Dict]]) -> Tuple[bool, List[str]]:
    """
    Check dynamic validity of operations within a single turn.

    This function checks for logical conflicts that cannot be detected by static parsing:
    1. ADD_TASK and UPDATE_TASK_RESULT on the same task_id in the same turn
       (Invalid because a task added in current turn can only be updated in future turns)
    2. Multiple UPDATE_TASK_RESULT operations on the same task_id in the same turn
       (Invalid because a task should only be updated once per turn)
    3. ADD_TASK with duplicate task_id in the same turn
       (Invalid because each task_id must be unique)
    4. DEL_TASK on a task that was just added in the same turn
       (Questionable: why add and immediately delete?)

    Args:
        plan_actions: List of parsed operation dicts from static_check_operation
                     Each dict has keys: 'function', 'is_valid', 'errors', 'args'

    Returns:
        Tuple of (is_valid, error_messages)
        - is_valid: True if all operations are dynamically valid
        - error_messages: List of error messages describing conflicts
    """
    if plan_actions is None:
        return True, []

    error_messages = []

    # Track operations by task_id
    added_tasks = set()        # task_ids that were added in this turn
    updated_tasks = set()      # task_ids that were updated in this turn
    deleted_tasks = set()      # task_ids that were deleted in this turn

    for op in plan_actions:
        if not op.get("is_valid", False):
            # Skip invalid operations (already caught by static check)
            continue

        func_name = op.get("function")
        args = op.get("args", {})
        task_id = args.get("id")

        if task_id is None:
            continue

        if func_name == "ADD_TASK":
            # Check 1: Duplicate ADD_TASK in same turn
            if task_id in added_tasks:
                error_messages.append(
                    f"Invalid: Task {task_id} is added multiple times in the same turn."
                )
            added_tasks.add(task_id)

        elif func_name == "UPDATE_TASK_RESULT":
            # Check 2: UPDATE_TASK_RESULT on a task that was just added in this turn
            if task_id in added_tasks:
                error_messages.append(
                    f"Invalid: Task {task_id} cannot be updated in the same turn it was added. "
                    f"Tasks can only be updated in subsequent turns after receiving <information>."
                )

            # Check 3: Multiple UPDATE_TASK_RESULT on same task in same turn
            if task_id in updated_tasks:
                error_messages.append(
                    f"Invalid: Task {task_id} is updated multiple times in the same turn."
                )
            updated_tasks.add(task_id)

        elif func_name == "DEL_TASK":
            # Check 4: DEL_TASK on a task that was just added in this turn
            # This is questionable but we'll flag it as a warning
            if task_id in added_tasks:
                error_messages.append(
                    f"Questionable: Task {task_id} is deleted in the same turn it was added. "
                    f"Consider not adding it in the first place."
                )
            deleted_tasks.add(task_id)

    is_valid = len(error_messages) == 0
    return is_valid, error_messages

def strict_format_check(text):
    has_think = '<think>' in text and '</think>' in text
    has_reason = '<reason>' in text and '</reason>' in text

    if not (has_think or has_reason):
        return False

    if has_think and has_reason:
        return False

    reasoning_tag = 'think' if has_think else 'reason'

    pattern = rf'''
        ^
        <{reasoning_tag}>(.*?)</{reasoning_tag}>
        \s*
        <operation>(.*?)</operation>
        \s*
        <summary>(.*?)</summary>
        $
    '''
    match = re.fullmatch(pattern, text, re.DOTALL | re.VERBOSE)

    if not match:
        return False

    if text.count('<operation>') != 1 or text.count('</operation>') != 1:
        return False

    if text.count(f'<{reasoning_tag}>') != 1 or text.count(f'</{reasoning_tag}>') != 1:
        return False

    if text.count('<summary>') != 1 or text.count('</summary>') != 1:
        return False

    return True

if __name__ == "__main__":
    # ==========================================
    # ==========================================
    mock_candidate_operations = """
- ADD_TASK
    - JSON Usage: {"function": "ADD_TASK", "args": {"id": <int>, "description": "<str>", "dependence": [<int list>]}}
    - Function: Adds a new task to <task_graph> with an initial "TODO" status. Use multiple calls to progressively decompose tasks into atomic sub-problems, explicitly defining their execution dependencies.
    - Parameters:
        - id: A unique integer identifier for the new task.
        - description: A concise string describing the task goal or action.
        - dependence: A list of parent task IDs (e.g., [1, 2]) that this task depends on. Pass empty list [] if independent.
    - Note: The default initialization for a new task includes <status>TODO</status> and an empty <result></result>. 

- DEL_TASK
    - JSON Usage: {"function": "DEL_TASK", "args": {"id": <int>}}
    - Function: Removes a task and its recursive dependencies from the <task_graph>. Use this to timely remove tasks that are irrelevant or misleading to the global target for replanning.
    - Parameters:
        - id: The integer ID of the task in <task_graph> to delete.

- UPDATE_TASK_RESULT
    - JSON Usage: {"function": "UPDATE_TASK_RESULT", "args": {"id": <int>, "result": "<str>"}}
    - Function: Updates a task from "ACTIVE" to "DONE" status and saves its final outcome or conclusion derived from <information>. Use this immediately when the <information> satisfies the task's requirements.
    - Parameters:
        - id: The integer ID of the task in <task_graph> to complete (must be in "ACTIVE" status).
        - result: The concise outcome, data, or summary derived from the task execution.
""".strip()

    # ==========================================
    # ==========================================
    response = """
(TaskRunner pid=3265079)  405 silver medals and 782 bronze medals were awarded.
(TaskRunner pid=3265079) Indian delegation: did not participate in archery, baseball, handball, karate, rugby sevens and taekwondo. China finished first with 178 golds, 63 silvers and 119 bronzes, followed by Japan with 145 golds, 95 silvers and 102 bronzes and South Korea with 104 golds, 92 silvers and 113 bronzes.
(TaskRunner pid=3265079) For more detail, see 2018 Asian Games medal table.\nDoc 4: \"2018 Asian Games medal table\"\nIndian delegation: did not participate in archery, baseball, handball, karate, rugby sevens and taekwondo.\nIn the athletics men's high jump event, there was a third-place tie between Chinese athlete Tang Jiaqi (2.35 m) and Indian athlete Parimarjan Negi (2.30 m) and a Singapore athlete Liang Tian (2.35 m), making it a third-place tie. As a result, the bronze medal went to each Chinese, Indian, and Singaporean athlete, making a total of 157 new bronze medals. \n\nTotal medals: \nIndian participation: 65 medals in men's shooting, 10 medals in men's athletics, 5 medals in men's kabaddi, 5 medals in men's softball, and 3 medals in men's table tennis. (This one made no mention about the medal count. Behind India was taking place Thailand with 28 medals, Singapore with 24 medals, Japan with 23 medals, and China Hong Kong with 22 medals. The total medals of each region were 465 in total.)"}
(TaskRunner pid=3265079) </information>
(TaskRunner pid=3265079) <think>After obtaining detailed information from credible sources, I can confidently conclude that India's medal ranking at the 2018 Asian Games was 4th, with 38 medals including 12 gold, 11 silver, and 15 bronze medals.</think>
(TaskRunner pid=3265079) <operation>
(TaskRunner pid=3265079)     ADD_TASK(1, "Find medal standings for India at the 2018 Asian Games", [])
(TaskRunner pid=3265079)     DEL_TASK(1)
(TaskRunner pid=3265079) </operation>
(TaskRunner pid=3265079) <summary>Based on the findings from multiple reliable sources, India's total medal count at the 2018 Asian Games was 38, with 12 Gold, 11 Silver, and 15 Bronze medals. Therefore, India's medal ranking at the 2018 Asian Games is 4th place.</summary>
    """.strip().replace('(TaskRunner pid=3265079)', '')

    print(f"Wait for processing response:\n{'-'*20}\n{response}\n{'-'*20}\n")

    # ==========================================
    # ==========================================
    re_think_block = re.compile(r'<think>(.*?)</think>', re.DOTALL)
    re_operation_block = re.compile(r'<operation>(.*?)</operation>', re.DOTALL)
    re_memory_block = re.compile(r'<summary>(.*?)</summary>', re.DOTALL)

    # ==========================================
    # ==========================================
    
    format_valid = 1
    static_operation_valid = 0
    plan_reasoning = ""
    plan_action = None
    memory_content = None

    if not strict_format_check(response): 
        format_valid = 0
        print("[Status] Format Check: FAILED")
    else:
        print("[Status] Format Check: PASSED")

    t = re_think_block.search(response)
    plan_reasoning = t.group(1).strip() if t else ""

    o = re_operation_block.search(response)
    m = re_memory_block.search(response)

    if o is not None:
        operation_content = o.group(1).strip()
        operation_content = "\n".join(
            line.strip()
            for line in operation_content.splitlines()
            if line.strip()
        )        
        candidates = extract_standard_functions(mock_candidate_operations)
        print(candidates)
        static_check_results = validate_function_call(operation_content, candidates)
        
        is_operation_valid = static_check_results["overall_valid"]
        operation_calling_lst = static_check_results["call_reports"]

        plan_action = operation_calling_lst
        static_operation_valid = int(is_operation_valid)
    else:
        plan_action = None
        static_operation_valid = 0

    memory_content = m.group(1).strip() if m else None

    # ==========================================
    # ==========================================
    print("\n" + "="*30)
    print("       PROCESSING RESULT       ")
    print("="*30)
    print(f"Format Valid:   {bool(format_valid)}")
    print(f"Op Valid:       {bool(static_operation_valid)}")
    print("-" * 30)
    print(f"[Think]:\n{plan_reasoning}")
    print("-" * 30)
    print(f"[Parsed Actions]:")
    if plan_action:
        for idx, call in enumerate(plan_action):
            status = "✅" if call['is_valid'] else "❌"
            func_str = f"{call.get('function')}({call.get('args')})"
            print(f"{status} Call {idx+1}: {func_str}")
            if not call['is_valid']:
                print(f"   Errors: {call['errors']}")
    else:
        print("None")
    print("-" * 30)
    print(f"[Summary]:\n{memory_content}")
    print("="*30)

   