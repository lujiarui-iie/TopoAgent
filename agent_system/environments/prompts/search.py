plan_state_format_desc = """
Within <plan_state>, plan revisions are enclosed within <replan_log> </replan_log> tags, where the details of deleted tasks are wrapped by <log> and </log>. The active workflow is structured as a <task_graph> composed of <task> nodes, each defining its objective (<description>), current progress (<status>: TODO|ACTIVE|DONE), final outcome (<result>), and the list of parent task IDs (<dependence>).
""".strip()

default_plan_state = """
<plan_state>
   <replan_log></replan_log>
   <task_graph></task_graph>
</plan_state>
""".strip()

candidate_operations = """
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
    - Function: Updates a task from "ACTIVE" to "DONE" status and saves its final outcome or conclusion derived from <information>. Use this immediately when the <information> explicitly confirms the successful completion of the task.
    - Parameters:
        - id: The integer ID of the task in <task_graph> to complete (must be in "ACTIVE" status).
        - result: The minimal and concise outcome, data, or summary derived from execution to address the task goal.
""".strip()

SEARCH_TEMPLATE_NO_PYTHON_NO_HIS = """
You are an advanced reasoning agent. To answer the given question, you must integrate dynamic planning, active information retrieval, and reflective summarization into a rigorous step-by-step execution.
Global Target: "{task_description}"

### Context History
Since this is the initial step of a total of {max_turns} steps, below is the default plan state wrapped by <plan_state> </plan_state>.
Default: {plan_state}

### Available Operations
You can manipulate the plan state exclusively via the following operations. Each operation in the list is a JSON object with "function" and "args" keys.
{candidate_operations}

### Decision Logic
At the initial step, decompose the global target into atomic, search-friendly subtasks with explicit dependencies.

### Output Format
<think>
[reasoning for plan]
</think>
<operation>
[valid JSON list of operations]
</operation>
<summary>
[reflective summary]
</summary>
""".strip()

SEARCH_TEMPLATE_NO_PYTHON = """
You are an advanced reasoning agent. To answer the given question, you must integrate dynamic planning, active information retrieval, and reflective summarization into a rigorous step-by-step execution.
Global Target: "{task_description}"

### Context History
Prior to this step, you have already taken {step_count} of a total of {max_turns} steps. Below is the interaction history where <plan_state> </plan_state> wrapped global plan and <summary> </summary> wrapped the last summary.
Plan State {step_count}: {plan_state}
Reflection {step_count}: {history}

### Available Operations
You can manipulate the plan state exclusively via the following operations. Each operation in the list is a JSON object with "function" and "args" keys.
{candidate_operations}

### Decision Logic
At each step, choose exactly ONE behavior based on context:
1. SEARCH_THEN_PLAN (step_count > 0 AND unresolved TODO/ACTIVE tasks exist)
   Trigger when: Current knowledge in context is insufficient to complete the next actionable task
   Action: Call a search engine to acquire missing knowledge wrapped by <information> and </information>. Based on retrieved information, autonomously assess whether the current plan state requires change. Then, if necessary, specify all changes exclusively using valid operations from Available Operations to progressively advance toward the global objective. Do not modify the plan state directly. Finally, reflect on the context to generate a comprehensive narrative summary. Integrate critical insights with factual details, while clearly highlighting any ambiguities or contradictions. Maintain a balance between conciseness and completeness so that this summary serves as the foundation to guide your future actions.
2. FINAL_ANSWER (ALL tasks status = DONE AND aggregated results fully address global target)
   Trigger when: Task graph is complete AND results collectively resolve the question
   Action: Synthesize final answer without further planning/searching

### Output Format
Strictly follow ONE of the following formats per step. 
1. SEARCH_THEN_PLAN
   Search Format: <think>
[reasoning process]
</think>
<search>
[query]
</search>
   Plan Format: <think>
[reasoning for plan]
</think>
<operation>
[valid JSON list of operations, or empty list]
</operation>
<summary>
[reflective summary]
</summary>
2. FINAL_ANSWER
   Format: <think>
[reasoning process]
</think>
<answer>
[final concise answer]
</answer>
""".strip()