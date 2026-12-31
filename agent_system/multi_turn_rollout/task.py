import re
import xml.etree.ElementTree as ET
import ast
from typing import List, Optional, Dict, Any, Tuple

class TaskGraphManager:
    def __init__(self, tokenizer=None, max_reasoning_tokens: int = 128, max_description_tokens: int = 64, max_result_tokens: int = 128, strict_auto_complete_last_active_task: bool = False):
        self.global_goal: str = ""
        self.tasks: Dict[int, Dict[str, Any]] = {}
        self.replan_log: List[Dict[str, str]] = []
        self.tokenizer = tokenizer
        self.max_reasoning_tokens = max_reasoning_tokens
        self.max_description_tokens = max_description_tokens
        self.max_result_tokens = max_result_tokens
        self.strict_auto_complete_last_active_task = strict_auto_complete_last_active_task

    def _get_tag_content(self, content: str, tag_name: str, required: bool = False, parent_context: str = ""):
        pattern = re.compile(rf"<{tag_name}>(.*?)</{tag_name}>", re.DOTALL)
        match = pattern.search(content)
        
        if match:
            return match.group(1)
        
        if required:
            error_msg = f"<{tag_name}> tag is missing."
            if parent_context:
                error_msg = f"{parent_context}: {error_msg}"
            raise ValueError(error_msg)
        return None

    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to max_tokens using tokenizer.
        If tokenizer is not available, return the original text.

        Args:
            text: The text to truncate
            max_tokens: Maximum number of tokens

        Returns:
            Truncated text (or original if tokenizer is None)
        """
        if self.tokenizer is None or not text:
            return text

        # Tokenize the text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        # Truncate to max_tokens
        if len(tokens) > max_tokens:
            truncated_tokens = tokens[:max_tokens]
            # Decode back to text
            truncated_text = self.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
            return truncated_text

        return text

    def load_state_from_xml(self, xml_state: str):
        if not xml_state or not xml_state.strip():
            raise ValueError("XML state string is empty.")

        replan_log_block = self._get_tag_content(xml_state, "replan_log", required=True)
        
        log_content_pattern = re.compile(
            r'(?:Reasons for deletion:\s*)'
            r'(?P<reasoning_content>.*?)'
            r'(?:\s*Description of the deleted task:\s*)'
            r'(?P<description>.*?)'
            r'(?:\s*Result of the deleted task:\s*(?P<result>.*))?'
            r'\s*$',
            re.DOTALL | re.IGNORECASE
        )

        self.replan_log = []
        
        log_entries = re.findall(r"<log>(.*?)</log>", replan_log_block, re.DOTALL)

        for log_text in log_entries:
            match = log_content_pattern.search(log_text)
            if match:
                think_text = match.group("reasoning_content").strip()
                desc_text = match.group("description").strip()
                result_text = match.group("result")
                res_text = result_text.strip() if result_text else ""
            else:
                raise ValueError("Replan log entry does not match expected format.")
            
            self.replan_log.append({
                "reasoning_content": think_text,
                "description": desc_text,
                "result": res_text
            })

        task_graph_block = self._get_tag_content(xml_state, "task_graph", required=True)

        self.tasks = {}
        
        task_entries = re.findall(r"<task>(.*?)</task>", task_graph_block, re.DOTALL)

        for task_xml in task_entries:
            id_text = self._get_tag_content(task_xml, "id")
            desc_text = self._get_tag_content(task_xml, "description")
            status_text = self._get_tag_content(task_xml, "status")
            dep_text = self._get_tag_content(task_xml, "dependence")
            res_text = self._get_tag_content(task_xml, "result")

            
            if id_text is None or not id_text.strip():
                raise ValueError("Task <id> is missing or empty.")
            
            t_id_str = id_text.strip()

            if desc_text is None:
                raise ValueError(f"Task {t_id_str}: <description> is missing.")
            
            if status_text is None:
                raise ValueError(f"Task {t_id_str}: <status> is missing.")

            if dep_text is None:
                raise ValueError(f"Task {t_id_str}: <dependence> tag is missing.")

            if res_text is None:
                raise ValueError(f"Task {t_id_str}: <result> tag is missing.")

            try:
                t_id = int(t_id_str)
                desc = desc_text.strip()
                status = status_text.strip()
                
                dependence = ast.literal_eval(dep_text.strip())
                
                result = res_text.strip()
                
                if status == "DONE":
                    if not result:
                        raise ValueError(f"Task {t_id} is DONE but <result> is empty.")
                elif status in ["TODO", "ACTIVE"]:
                    pass
                else:
                    raise ValueError(f"Task {t_id} has invalid status: {status}")

                self.tasks[t_id] = {
                    "id": t_id,
                    "description": desc,
                    "dependence": dependence,
                    "status": status,
                    "result": result
                }

            except (ValueError, SyntaxError) as e:
                if "Task" in str(e) and "is missing" in str(e):
                    raise e
                if "invalid status" in str(e) or "is DONE but" in str(e):
                    raise e
                raise ValueError(f"Error parsing task node: {e}")


    def dump_state_to_xml(self) -> str:
        # 1. Global Goal
        xml_str = "<plan_state>\n"
        # xml_str += f"\t<global_goal>{self.global_goal}</global_goal>\n"

        # 2. Replan Log
        xml_str += "\t<replan_log>"
        xml_str += "\n" if self.replan_log else ""
        for entry in self.replan_log:
            xml_str += "\t\t<log>\n"
            xml_str += f"\t\t\tReasons for deletion: {entry['reasoning_content']}\n"
            xml_str += f"\t\t\tDescription of the deleted task: {entry['description']}\n"
            if entry.get('result'):
                xml_str += f"\t\t\tResult of the deleted task: {entry['result']}\n"
            xml_str += "\t\t</log>\n"
        xml_str += "\t" if self.replan_log else ""
        xml_str += "</replan_log>\n"

        # 3. Task Graph
        xml_str += "\t<task_graph>"
        xml_str += "\n" if self.tasks else ""
        for t_id in sorted(self.tasks.keys()):
            task = self.tasks[t_id]
            xml_str += "\t\t<task>\n"
            xml_str += f"\t\t\t<id>{task['id']}</id>\n"
            xml_str += f"\t\t\t<description>{task['description']}</description>\n"
            xml_str += f"\t\t\t<dependence>{task['dependence']}</dependence>\n"
            xml_str += f"\t\t\t<status>{task['status']}</status>\n"
            xml_str += f"\t\t\t<result>{task['result']}</result>\n"
            xml_str += "\t\t</task>\n"
        xml_str += "\t" if self.tasks else ""
        xml_str += "</task_graph>\n"

        xml_str += "</plan_state>"

        return xml_str

    # ==========================
    # Operations
    # ==========================

    def add_task(self, id: int, description: str, dependence: list):
        if id in self.tasks:
            raise ValueError(f"Task ID {id} already exists.")
        
        for dep_id in dependence:
            if dep_id not in self.tasks:
                raise ValueError(f"Dependency Task ID {dep_id} does not exist.")

        self.tasks[id] = {
            "id": id,
            "description": description,
            "dependence": dependence,
            "status": "TODO",
            "result": ""
        }

    def del_task(self, id: int, reasoning_content: str) -> List[int]:
        if id not in self.tasks:
            raise ValueError(f"Task ID {id} not found.")

        target_desc = self.tasks[id]['description']
        target_res = self.tasks[id]['result']

        to_delete = set()
        queue = [id]
        while queue:
            curr = queue.pop(0)
            if curr in to_delete: continue
            to_delete.add(curr)
            for tid, task in self.tasks.items():
                if tid not in to_delete and curr in task["dependence"]:
                    queue.append(tid)

        deleted_ids = sorted(list(to_delete))
        for tid in deleted_ids:
            if tid in self.tasks:
                del self.tasks[tid]

        # Truncate reasoning_content to max_reasoning_tokens
        truncated_reasoning = self._truncate_text(reasoning_content, self.max_reasoning_tokens)
        truncated_description = self._truncate_text(target_desc, self.max_description_tokens)
        truncated_result = self._truncate_text(target_res, self.max_result_tokens)

        log_entry = {
            "reasoning_content": truncated_reasoning,
            "description": truncated_description,
            "result": truncated_result,
            "deleted_ids": deleted_ids
        }
        self.replan_log = [log_entry]

        return deleted_ids

    def update_task_result(self, id: int, result: str):
        if id not in self.tasks:
            raise ValueError(f"Task ID {id} not found.")
        
        task = self.tasks[id]
        
        if task["status"] != "ACTIVE":
            raise ValueError(f"Task {id} is '{task['status']}', but must be 'ACTIVE' to update result.")

        if not result or not result.strip():
            raise ValueError(f"Result for Task {id} cannot be empty when marking as DONE.")

        task["result"] = result
        task["status"] = "DONE"

    def semantic_check(self):
        if not self.tasks:
            return

        has_active = any(t["status"] == "ACTIVE" for t in self.tasks.values())
        if has_active:
            return

        candidates = []
        for tid, task in self.tasks.items():
            if task["status"] == "TODO":
                deps_met = True
                for dep_id in task["dependence"]:
                    if self.tasks.get(dep_id, {}).get("status") != "DONE":
                        deps_met = False
                        break
                if deps_met:
                    candidates.append(tid)

        if candidates:
            next_id = sorted(candidates)[0]
            self.tasks[next_id]["status"] = "ACTIVE"

    def auto_complete_last_active_task(self) -> bool:
        active_tasks = []
        non_done_count = 0

        for tid, task in self.tasks.items():
            status = task.get("status")
            if status != "DONE":
                non_done_count += 1
            if status == "ACTIVE":
                active_tasks.append((tid, task))

        if len(active_tasks) != 1:
            return False

        if self.strict_auto_complete_last_active_task and non_done_count != 1:
            return False

        task_id, task = active_tasks[0]

        for dep_id in task.get("dependence", []):
            if dep_id in self.tasks and self.tasks[dep_id].get("status") != "DONE":
                return False

        self.tasks[task_id]["status"] = "DONE"
        self.tasks[task_id]["result"] = "Determine the answer from known information"
        return True
