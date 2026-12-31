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

"""
Credit Allocation Algorithm for Task Graph

This module implements a credit allocation mechanism that assigns scores to each
operation (ADD_TASK, UPDATE_TASK_RESULT, DEL_TASK) based on their contribution
to the final answer.

Key Concepts:
- Graph structure: ADD_TASK adds nodes, dependence defines edges (dep -> node)
- DEL_TASK deletes nodes recursively (all nodes depending on deleted node are also deleted)
- Out-degree 0 nodes are considered as evidence nodes for the final answer
- Each node's score = number of nodes from itself (inclusive) to all out-degree 0 nodes
- DEL_TASK scores are calculated on the subgraph of deleted nodes

Credit Allocation Rules (Unified for both correct and wrong answers):
1. Build the final graph with only DONE nodes
2. Compute node scores using tree-based propagation:
   - Leaf nodes (out-degree 0) get base score:
     * EM=1 (correct): base score = 1.0
     * EM=0 (wrong): base score = num_done_nodes / max_turn
   - Each node's score = (count of reachable nodes to leaves) * base_score
   - Apply tanh normalization: score = tanh(score / max_turn)
3. ADD_TASK score = node's propagated score (if not deleted)
4. UPDATE_TASK_RESULT score = same as ADD_TASK for the same node
5. DEL_TASK: +score to DEL turn, -score to ADD turn, -score to UPDATE turn
6. Non-DONE nodes are treated as deleted (penalty to ADD turn)

IMPORTANT: All score calculations (DONE, deleted, non-DONE) use the SAME em_score
to ensure consistent baseline. This prevents inconsistent incentives where deletion
could be more valuable than completion when the answer is wrong.
"""

from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
import copy
import numpy as np


class TaskGraph:
    """
    Represents a task graph with nodes and directed edges.
    Edge direction: dependency -> dependent (if B depends on A, edge is A -> B)
    """

    def __init__(self):
        self.nodes: Dict[int, Dict] = {}  # task_id -> task_info
        self.out_edges: Dict[int, Set[int]] = defaultdict(set)  # node -> nodes that depend on it
        self.in_edges: Dict[int, Set[int]] = defaultdict(set)   # node -> nodes it depends on

    def add_node(self, task_id: int, task_info: Dict):
        """Add a node to the graph."""
        self.nodes[task_id] = task_info
        # Build edges from dependencies
        for dep_id in task_info.get("dependence", []):
            if dep_id in self.nodes:
                self.out_edges[dep_id].add(task_id)
                self.in_edges[task_id].add(dep_id)

    def remove_node(self, task_id: int) -> Set[int]:
        """
        Remove a node and all nodes that depend on it (recursively).
        Returns the set of all removed node IDs.
        """
        removed = set()
        to_remove = [task_id]

        while to_remove:
            node_id = to_remove.pop()
            if node_id not in self.nodes or node_id in removed:
                continue

            removed.add(node_id)

            # Find all nodes that depend on this node (cascade delete)
            dependents = list(self.out_edges.get(node_id, set()))
            to_remove.extend(dependents)

        # Actually remove the nodes
        for node_id in removed:
            if node_id in self.nodes:
                del self.nodes[node_id]
            # Clean up edges
            for dep_id in list(self.in_edges.get(node_id, set())):
                self.out_edges[dep_id].discard(node_id)
            for dependent_id in list(self.out_edges.get(node_id, set())):
                self.in_edges[dependent_id].discard(node_id)
            if node_id in self.out_edges:
                del self.out_edges[node_id]
            if node_id in self.in_edges:
                del self.in_edges[node_id]

        return removed

    def get_out_degree_zero_nodes(self) -> Set[int]:
        """Get all nodes with out-degree 0 (no other nodes depend on them)."""
        return {
            node_id for node_id in self.nodes
            if len(self.out_edges.get(node_id, set())) == 0
        }

    def get_in_degree_zero_nodes(self) -> Set[int]:
        """Get all nodes with in-degree 0 (no dependencies)."""
        return {
            node_id for node_id in self.nodes
            if len(self.in_edges.get(node_id, set())) == 0
        }

    def copy(self) -> 'TaskGraph':
        """Create a deep copy of the graph."""
        new_graph = TaskGraph()
        new_graph.nodes = copy.deepcopy(self.nodes)
        new_graph.out_edges = defaultdict(set, {k: set(v) for k, v in self.out_edges.items()})
        new_graph.in_edges = defaultdict(set, {k: set(v) for k, v in self.in_edges.items()})
        return new_graph

    @classmethod
    def from_tasks_dict(cls, tasks: Dict[int, Dict]) -> 'TaskGraph':
        """Build a TaskGraph from a dictionary of tasks."""
        graph = cls()
        # Sort by ID to ensure dependencies are added before dependents
        for task_id in sorted(tasks.keys()):
            graph.add_node(task_id, tasks[task_id])
        return graph


class CreditAllocator:
    """
    Allocates credit to operations in a task graph based on their contribution
    to the final answer.
    """

    def __init__(self, task_graph_manager=None, eta: float = 0.99):
        """
        Initialize the credit allocator.

        Args:
            task_graph_manager: Optional TaskGraphManager instance (for compatibility)
            eta: Decay factor for topological credit propagation (default: 0.99)
        """
        self.task_manager = task_graph_manager
        self.eta = eta


    def _build_operation_graph(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        full_tasks_history: Optional[Dict[int, Dict]] = None,
    ) -> Dict[str, Any]:
        task_lookup = dict(full_tasks_history) if full_tasks_history else dict(final_tasks)

        all_operations = []
        operation_children: Dict[str, Set[str]] = {}
        operation_parents: Dict[str, Set[str]] = {}
        add_op_keys: Dict[int, str] = {}
        update_op_keys: Dict[int, str] = {}

        for turn_idx, operations in enumerate(trajectory_operations):
            for op in operations:
                op_type = op.get("operation_type")
                task_id = op.get("task_id")

                if op_type is None or task_id is None:
                    continue

                op_key = f"{turn_idx}:{op_type}:{task_id}"
                all_operations.append((turn_idx, op, op_key))
                operation_children[op_key] = set()
                operation_parents[op_key] = set()

                if op_type == "ADD_TASK":
                    add_op_keys[task_id] = op_key
                elif op_type == "UPDATE_TASK_RESULT":
                    update_op_keys[task_id] = op_key

        for turn_idx, op, op_key in all_operations:
            op_type = op.get("operation_type")
            task_id = op.get("task_id")

            if op_type == "ADD_TASK":
                if task_id in task_lookup:
                    task_info = task_lookup[task_id]
                    dependencies = task_info.get("dependence", [])
                    for dep_id in dependencies:
                        if dep_id in add_op_keys:
                            parent_key = add_op_keys[dep_id]
                            operation_children[parent_key].add(op_key)
                            operation_parents[op_key].add(parent_key)

            elif op_type == "UPDATE_TASK_RESULT":
                if task_id in add_op_keys:
                    parent_key = add_op_keys[task_id]
                    operation_children[parent_key].add(op_key)
                    operation_parents[op_key].add(parent_key)

                if task_id in task_lookup:
                    task_info = task_lookup[task_id]
                    dependencies = task_info.get("dependence", [])
                    for dep_id in dependencies:
                        if dep_id in update_op_keys:
                            parent_key = update_op_keys[dep_id]
                            operation_children[parent_key].add(op_key)
                            operation_parents[op_key].add(parent_key)

        return {
            "task_lookup": task_lookup,
            "all_operations": all_operations,
            "operation_children": operation_children,
            "operation_parents": operation_parents,
            "add_op_keys": add_op_keys,
            "update_op_keys": update_op_keys,
        }

    def _compute_operation_scores_max_propagation(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        em_score: float = 1.0,
        full_tasks_history: Optional[Dict[int, Dict]] = None,
    ) -> Tuple[Dict[str, float], List[int]]:
        """
        Compute operation scores using max-propagation algorithm.

        Algorithm:
        - Leaf operations (no children): V = EM
        - Non-leaf operations: V(u) = max_{v ∈ Children(u)} (η · V(v))
        - DEL_TASK operations: V = 0
        - After propagation, operations on non-DONE tasks are set to 0
        """
        graph_data = self._build_operation_graph(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            full_tasks_history=full_tasks_history,
        )
        all_operations = graph_data["all_operations"]
        operation_children = graph_data["operation_children"]

        operation_scores = {}
        base_score = max(float(em_score), 0.1)
        computed = {}
        visiting: Set[str] = set()

        def compute_score(op_key: str) -> float:
            if op_key in computed:
                return computed[op_key]
            if op_key in visiting:
                return 0.0

            parts = op_key.split(":")
            if len(parts) < 2:
                computed[op_key] = 0.0
                return 0.0

            op_type = parts[1]
            if op_type == "DEL_TASK":
                computed[op_key] = 0.0
                return 0.0

            visiting.add(op_key)
            children = operation_children.get(op_key, set())

            if not children:
                score = base_score
                visiting.remove(op_key)
                computed[op_key] = score
                return score

            max_child_score = 0.0
            for child_key in children:
                child_score = compute_score(child_key)
                max_child_score = max(max_child_score, self.eta * child_score)

            visiting.remove(op_key)
            computed[op_key] = max_child_score
            return max_child_score

        for turn_idx, op, op_key in all_operations:
            operation_scores[op_key] = compute_score(op_key)

        for turn_idx, op, op_key in all_operations:
            op_type = op.get("operation_type")
            if op_type not in {"ADD_TASK", "UPDATE_TASK_RESULT"}:
                continue

            task_id = op.get("task_id")
            if task_id is None:
                operation_scores[op_key] = 0.0
                continue

            task_info = final_tasks.get(task_id)
            if task_info is None or task_info.get("status") != "DONE":
                operation_scores[op_key] = 0.0

        operations_per_turn = []
        for turn_idx, operations in enumerate(trajectory_operations):
            count = sum(1 for op in operations
                       if op.get("operation_type") != "DEL_TASK"
                       and op.get("task_id") is not None)
            operations_per_turn.append(count)

        return operation_scores, operations_per_turn

    def _compute_del_operation_scores_from_del_graph(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        operation_scores: Dict[str, float],
        full_tasks_history: Optional[Dict[int, Dict]] = None,
    ) -> Dict[int, float]:
        graph_data = self._build_operation_graph(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            full_tasks_history=full_tasks_history,
        )
        operation_children = graph_data["operation_children"]
        operation_parents = graph_data["operation_parents"]
        add_op_keys = graph_data["add_op_keys"]
        update_op_keys = graph_data["update_op_keys"]

        final_done_task_ids = {
            tid for tid, task in final_tasks.items()
            if task.get("status") == "DONE"
        }
        final_op_keys: Set[str] = set()
        for task_id in final_done_task_ids:
            if task_id in add_op_keys:
                final_op_keys.add(add_op_keys[task_id])
            if task_id in update_op_keys:
                final_op_keys.add(update_op_keys[task_id])

        del_op_keys: Set[str] = set()

        for task_id, task in final_tasks.items():
            if task.get("status") != "DONE" and task_id in add_op_keys:
                del_op_keys.add(add_op_keys[task_id])

        del_task_ids_from_ops: Set[int] = set()
        for operations in trajectory_operations:
            for op in operations:
                if op.get("operation_type") != "DEL_TASK":
                    continue
                task_id = op.get("task_id")
                if task_id is not None:
                    del_task_ids_from_ops.add(task_id)
                raw_deleted_ids = op.get("deleted_ids", None)
                if raw_deleted_ids is not None:
                    try:
                        del_task_ids_from_ops.update(set(raw_deleted_ids))
                    except TypeError:
                        pass

        for task_id in del_task_ids_from_ops:
            if task_id in add_op_keys:
                del_op_keys.add(add_op_keys[task_id])
            if task_id in update_op_keys:
                del_op_keys.add(update_op_keys[task_id])

        if not del_op_keys:
            return {}

        del_children: Dict[str, Set[str]] = {op_key: set() for op_key in del_op_keys}
        del_parents: Dict[str, Set[str]] = {op_key: set() for op_key in del_op_keys}
        for op_key in del_op_keys:
            for child_key in operation_children.get(op_key, set()):
                if child_key in del_op_keys:
                    del_children[op_key].add(child_key)
                    del_parents[child_key].add(op_key)

        del_scores: Dict[str, float] = {op_key: 0.0 for op_key in del_op_keys}
        queue: List[str] = []

        for op_key in del_op_keys:
            if del_parents[op_key]:
                continue
            parent_scores = [
                float(operation_scores.get(parent_key, 0.0))
                for parent_key in operation_parents.get(op_key, set())
                if parent_key in final_op_keys
            ]
            if parent_scores:
                del_scores[op_key] = min(1.0, max(parent_scores) / max(self.eta, 1e-8))
            else:
                del_scores[op_key] = 0.0
            queue.append(op_key)

        head = 0
        while head < len(queue):
            parent_key = queue[head]
            head += 1
            parent_score = del_scores.get(parent_key, 0.0)
            for child_key in del_children.get(parent_key, set()):
                candidate_score = parent_score * self.eta
                if candidate_score > del_scores.get(child_key, 0.0):
                    del_scores[child_key] = candidate_score
                    queue.append(child_key)

        del_operation_scores: Dict[int, float] = {}
        for task_id in del_task_ids_from_ops:
            candidate_scores: List[float] = []
            if task_id in add_op_keys:
                candidate_scores.append(float(del_scores.get(add_op_keys[task_id], 0.0)))
            if task_id in update_op_keys:
                candidate_scores.append(float(del_scores.get(update_op_keys[task_id], 0.0)))
            del_operation_scores[task_id] = max(candidate_scores) if candidate_scores else 0.0

        return del_operation_scores






    def allocate_credit_max_propagation(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        em_score: float = 1.0,
        full_tasks_history: Optional[Dict[int, Dict]] = None,
    ) -> List[float]:
        """
        Allocate turn-level credit with max-propagation operation scoring.

        Rules:
        - Leaf operation score = EM
        - Non-leaf operation score = max(eta * child_score)
        - DEL_TASK score = 0
        - Turn score = mean(scores of operations in this turn)
        - Empty operation list turn score = 0

        Args:
            trajectory_operations: List of operations for each turn
            final_tasks: Final state of tasks
            em_score: EM score (1.0 for correct, 0.0 for wrong)
            full_tasks_history: Complete history of all tasks (including deleted ones)
        """
        num_turns = len(trajectory_operations)
        if num_turns == 0:
            return []

        operation_scores, _ = self._compute_operation_scores_max_propagation(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            em_score=em_score,
            full_tasks_history=full_tasks_history,
        )

        turn_scores: List[float] = [0.0] * num_turns

        # Build lookup for DEL_TASK depth computation.
        # Use full_tasks_history if available (contains all tasks including deleted ones),
        # otherwise fallback to final_tasks.
        task_lookup: Dict[int, Dict] = {}
        if full_tasks_history:
            task_lookup = dict(full_tasks_history)
        else:
            task_lookup = dict(final_tasks)

        for turn_idx, operations in enumerate(trajectory_operations):
            op_scores: List[float] = []

            for op in operations:
                op_type = op.get("operation_type")
                task_id = op.get("task_id")

                if op_type not in {"ADD_TASK", "UPDATE_TASK_RESULT", "DEL_TASK"}:
                    continue

                if op_type == "DEL_TASK":
                    del_score = self._compute_del_operation_score(
                        op=op,
                        task_lookup=task_lookup,
                        em_score=em_score,
                    )
                    op_scores.append(float(del_score))
                    continue

                op_key = f"{turn_idx}:{op_type}:{task_id}"
                op_scores.append(float(operation_scores.get(op_key, 0.0)))

            turn_scores[turn_idx] = float(np.mean(op_scores)) if op_scores else 0.0

        return turn_scores



    def allocate_credit(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        score: float,
        full_tasks_history: Optional[Dict[int, Dict]] = None,
        max_turn: int = 10,
        answer_turn_indices: Optional[List[int]] = None
    ) -> List[float]:
        """
        Allocate credit to each turn based on the task graph and final score.

        This is the main entry point for credit allocation. Uses unified tree-based
        approach with a continuous final score instead of binary EM correctness.

        Args:
            trajectory_operations: List of operations for each turn
                Each operation should have:
                - 'operation_type': 'ADD_TASK', 'UPDATE_TASK_RESULT', or 'DEL_TASK'
                - 'task_id': the affected task ID
                - 'deleted_ids': (for DEL_TASK) set of all deleted IDs including cascade
                - 'task_info': (for ADD_TASK) the task information dict
            final_tasks: Final state of tasks after all operations
            score: Final answer score, can be fractional
            full_tasks_history: All tasks that ever existed (optional, for deleted subgraph)
            max_turn: Maximum number of turns (for normalization)
            answer_turn_indices: Optional list of turn indices that are answer turns

        Returns:
            List of scores for each turn
        """
        em_score = float(score)

        # Keep original unified allocation for reference
        # return self.allocate_credit_unified(
        #     trajectory_operations, final_tasks, full_tasks_history, max_turn, em_score, answer_turn_indices
        # )

        return self.allocate_credit_max_propagation(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            em_score=em_score,
            full_tasks_history=full_tasks_history,
        )

    def allocate_credit_functional_components(
        self,
        trajectory_operations: List[List[Dict]],
        final_tasks: Dict[int, Dict],
        em_score: float = 1.0,
        full_tasks_history: Optional[Dict[int, Dict]] = None,
        tasks_state_snapshots: Optional[List[Dict[int, Dict]]] = None,
        answer_turn_indices: Optional[List[int]] = None,
    ) -> Dict[str, List[float]]:
        """
        Compute per-turn credit components for functional_grouped advantage.

        Returns a dict with per-turn arrays:
        - 'op_sum_scores':  sum of operation scores in each turn
        - 'op_counts':      number of scored operations in each turn
        - 'intask_decay_scores': intask-cycle decay score per turn
        - 'group1_base_scores': (op_sum + intask_decay) / (op_count + 1)
        - 'group2_base_scores': intask_decay
        - 'turn_scores':    legacy-compatible turn scores (mean of op scores)

        intask_decay semantics:
        - Infer each task lifecycle from per-turn task-state snapshots.
        - Start turn = first turn where the task status is ACTIVE.
        - End turn = first turn where the task status becomes DONE.
        - The decay range includes both start and end turns.
        - decay_t = em_score * eta^(end_turn - t), so the end turn gets full weight.
        - Multiple tasks overlapping the same turn are aggregated via max.
        - Only tasks whose final status is DONE and that have a valid ACTIVE→DONE lifecycle participate.
        """
        num_turns = len(trajectory_operations)
        empty_result: Dict[str, List[float]] = {
            'op_sum_scores': [],
            'op_counts': [],
            'intask_decay_scores': [],
            'group1_base_scores': [],
            'group2_base_scores': [],
            'turn_scores': [],
        }
        if num_turns == 0:
            return empty_result

        # ------------------------------------------------------------------
        # Step 1: op scores (reuse existing max-propagation)
        # ------------------------------------------------------------------
        operation_scores, _ = self._compute_operation_scores_max_propagation(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            em_score=em_score,
            full_tasks_history=full_tasks_history,
        )

        task_lookup: Dict[int, Dict] = {}
        if full_tasks_history:
            task_lookup = dict(full_tasks_history)
        else:
            task_lookup = dict(final_tasks)

        del_operation_scores = self._compute_del_operation_scores_from_del_graph(
            trajectory_operations=trajectory_operations,
            final_tasks=final_tasks,
            operation_scores=operation_scores,
            full_tasks_history=full_tasks_history,
        )

        op_sum_scores: List[float] = [0.0] * num_turns
        op_counts: List[int] = [0] * num_turns

        for turn_idx, operations in enumerate(trajectory_operations):
            turn_op_scores: List[float] = []
            for op in operations:
                op_type = op.get("operation_type")
                task_id = op.get("task_id")

                if op_type not in {"ADD_TASK", "UPDATE_TASK_RESULT", "DEL_TASK"}:
                    continue

                if op_type == "DEL_TASK":
                    turn_op_scores.append(float(del_operation_scores.get(task_id, 0.0)))
                    continue

                op_key = f"{turn_idx}:{op_type}:{task_id}"
                turn_op_scores.append(float(operation_scores.get(op_key, 0.0)))

            op_sum_scores[turn_idx] = sum(turn_op_scores)
            op_counts[turn_idx] = len(turn_op_scores)

        # ------------------------------------------------------------------
        # Step 2: intask_decay
        # ------------------------------------------------------------------
        # Infer lifecycle from per-turn task snapshots instead of ADD/UPDATE ops.
        base_score = max(float(em_score), 0.1)
        intask_decay_contribs: List[List[float]] = [[] for _ in range(num_turns)]

        if tasks_state_snapshots:
            num_snapshot_turns = min(num_turns, len(tasks_state_snapshots))
            done_task_ids = {
                tid for tid, task in final_tasks.items()
                if task.get("status") == "DONE"
            }

            for task_id in done_task_ids:
                active_turn: Optional[int] = None
                done_turn: Optional[int] = None

                for turn_idx in range(num_snapshot_turns):
                    snapshot = tasks_state_snapshots[turn_idx] or {}
                    task_info = snapshot.get(task_id)
                    if not isinstance(task_info, dict):
                        continue

                    status = task_info.get("status")
                    if active_turn is None and status == "ACTIVE":
                        active_turn = turn_idx
                    if active_turn is not None and status == "DONE":
                        done_turn = turn_idx
                        break

                if active_turn is None or done_turn is None or done_turn < active_turn:
                    continue

                for t in range(active_turn, min(done_turn + 1, num_turns)):
                    decay_t = base_score * (self.eta ** (done_turn - t))
                    intask_decay_contribs[t].append(decay_t)

        # Aggregate: max
        intask_decay_scores: List[float] = [0.0] * num_turns
        for t in range(num_turns):
            if intask_decay_contribs[t]:
                intask_decay_scores[t] = float(np.max(intask_decay_contribs[t]))

        # Terminal/answer turn in-task decay aligns directly with base_score.
        if answer_turn_indices is not None:
            for turn_idx in answer_turn_indices:
                if 0 <= turn_idx < num_turns:
                    intask_decay_scores[turn_idx] = base_score

        # ------------------------------------------------------------------
        # Step 3: compose group scores
        # ------------------------------------------------------------------
        group1_base_scores: List[float] = [0.0] * num_turns
        group2_base_scores: List[float] = [0.0] * num_turns
        turn_scores: List[float] = [0.0] * num_turns

        for t in range(num_turns):
            # group1: (sum_op + intask_decay) / (op_num + 1)
            group1_base_scores[t] = (op_sum_scores[t] + intask_decay_scores[t]) / (op_counts[t] + 1)
            # group2: intask_decay
            group2_base_scores[t] = intask_decay_scores[t]
            # legacy: mean of op scores (same as allocate_credit_max_propagation)
            turn_scores[t] = op_sum_scores[t] / op_counts[t] if op_counts[t] > 0 else 0.0

        return {
            'op_sum_scores': op_sum_scores,
            'op_counts': op_counts,
            'intask_decay_scores': intask_decay_scores,
            'group1_base_scores': group1_base_scores,
            'group2_base_scores': group2_base_scores,
            'turn_scores': turn_scores,
        }


def build_trajectory_operations(
    operations_log: List[Dict],
    task_snapshots: Optional[List[Dict[int, Dict]]] = None
) -> Tuple[List[List[Dict]], Dict[int, Dict]]:
    """
    Build trajectory operations from an operations log.

    This helper function converts a flat list of operations into a per-turn structure
    and tracks the full task history.

    Args:
        operations_log: List of operations, each with:
            - 'turn_idx': which turn this operation occurred in
            - 'operation_type': 'ADD_TASK', 'UPDATE_TASK_RESULT', 'DEL_TASK'
            - 'task_id': affected task ID
            - 'task_info': (for ADD_TASK) task information
            - 'deleted_ids': (for DEL_TASK) cascade deleted IDs
        task_snapshots: Optional list of task state snapshots per turn

    Returns:
        Tuple of (trajectory_operations, full_tasks_history)
    """
    # Group operations by turn
    turn_ops: Dict[int, List[Dict]] = defaultdict(list)
    full_tasks_history: Dict[int, Dict] = {}

    for op in operations_log:
        turn_idx = op.get("turn_idx", 0)
        turn_ops[turn_idx].append(op)

        if op.get("operation_type") == "ADD_TASK" and "task_info" in op:
            task_id = op["task_id"]
            full_tasks_history[task_id] = op["task_info"]

    # Convert to list format
    if turn_ops:
        max_turn = max(turn_ops.keys())
        trajectory_operations = [turn_ops.get(i, []) for i in range(max_turn + 1)]
    else:
        trajectory_operations = []

    return trajectory_operations, full_tasks_history


def compute_trajectory_credit_scores(
    traj_operations_history: List[List[Dict]],
    final_tasks: Dict[int, Dict],
    full_tasks_history: Dict[int, Dict],
    score: float,
    max_turn: int = 10,
    answer_turn_indices: Optional[List[int]] = None
) -> np.ndarray:
    """
    Compute credit scores for each turn in a trajectory.

    Args:
        traj_operations_history: List of operations for each turn
        final_tasks: Final task graph state
        full_tasks_history: All tasks that ever existed
        score: Final answer score, can be fractional
        max_turn: Maximum number of turns (for normalization)
        answer_turn_indices: Optional list of turn indices that are answer turns

    Returns:
        np.ndarray: Credit scores for each turn
    """
    allocator = CreditAllocator()
    turn_scores = allocator.allocate_credit(
        trajectory_operations=traj_operations_history,
        final_tasks=final_tasks,
        score=score,
        full_tasks_history=full_tasks_history,
        max_turn=max_turn,
        answer_turn_indices=answer_turn_indices
    )
    return np.array(turn_scores, dtype=np.float32)


def compute_trajectory_credit_components(
    traj_operations_history: List[List[Dict]],
    final_tasks: Dict[int, Dict],
    full_tasks_history: Dict[int, Dict],
    tasks_state_snapshots: Optional[List[Dict[int, Dict]]] = None,
    score: float = 0.0,
    max_turn: int = 10,
    answer_turn_indices: Optional[List[int]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute per-turn credit components for functional_grouped advantage.

    Returns dict with np.float32 arrays:
    - 'op_sum_scores', 'op_counts', 'intask_decay_scores'
    - 'group1_base_scores', 'group2_base_scores'
    - 'turn_scores' (legacy compatible)
    """
    allocator = CreditAllocator()
    components = allocator.allocate_credit_functional_components(
        trajectory_operations=traj_operations_history,
        final_tasks=final_tasks,
        em_score=float(score),
        full_tasks_history=full_tasks_history,
        tasks_state_snapshots=tasks_state_snapshots,
        answer_turn_indices=answer_turn_indices,
    )
    return {k: np.array(v, dtype=np.float32) for k, v in components.items()}


def compute_batch_credit_scores(
    batch_traj_data: List[Dict[str, Any]],
    batch_size: int,
    num_turns: int,
    max_turn: int = 10,
) -> np.ndarray:
    """
    Compute credit scores for a batch of trajectories.

    Args:
        batch_traj_data: List of trajectory data dicts, each containing:
            - 'operations_history': List[List[Dict]] - operations per turn
            - 'final_tasks': Dict[int, Dict] - final task graph
            - 'full_tasks_history': Dict[int, Dict] - all tasks ever created
            - 'score': float - final answer score
        batch_size: Number of samples in batch
        num_turns: Number of turns
        max_turn: Maximum number of turns (for normalization)

    Returns:
        np.ndarray: Shape (batch_size,) credit scores for each sample
    """
    credit_scores = np.zeros(batch_size, dtype=np.float32)

    for i, traj_data in enumerate(batch_traj_data):
        if traj_data is None:
            continue

        score = float(traj_data.get('score', 1.0 if traj_data.get('answer_correct', False) else 0.0))
        turn_scores = compute_trajectory_credit_scores(
            traj_operations_history=traj_data.get('operations_history', []),
            final_tasks=traj_data.get('final_tasks', {}),
            full_tasks_history=traj_data.get('full_tasks_history', {}),
            score=score,
            max_turn=max_turn
        )

        # Sum all turn scores for this trajectory
        credit_scores[i] = turn_scores.sum() if len(turn_scores) > 0 else 0.0

    return credit_scores


