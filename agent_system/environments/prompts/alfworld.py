
alfworld_plan_state_format_desc = """
Within <plan_state>, plan revisions are enclosed within <replan_log> </replan_log> tags, where the details of deleted tasks are wrapped by <log> and </log>. The active workflow is structured as a <task_graph> composed of <task> nodes, each defining its phase objective (<description>, representing a sub-goal phase NOT an atomic action), current progress (<status>: TODO|ACTIVE|DONE), final outcome (<result>), and the list of parent task IDs (<dependence>).
""".strip()

alfworld_default_plan_state = """
<plan_state>
   <replan_log></replan_log>
   <task_graph></task_graph>
</plan_state>
""".strip()

alfworld_candidate_operations = """
- ADD_TASK
    - JSON Usage: {"function": "ADD_TASK", "args": {"id": <int>, "description": "<str>", "dependence": [<int list>]}}
    - Function: Adds a new task to <task_graph> with an initial "TODO" status. Use multiple calls to progressively decompose task into subtasks with appropriate granularity (e.g., "Locate and retrieve cloth", "Clean cloth at sinkbasin", "Place clean cloth in bathtubbasin"), explicitly defining their execution dependencies.
    - Parameters:
        - id: A unique integer identifier for the new task.
        - description: A concise string describing the phase objective (e.g., "Clean cloth at sinkbasin", rather than "Goto sinkbasin").
        - dependence: A list of parent task IDs (e.g., [1, 2]) that this task depends on. Pass empty list [] if independent.
    - Note: The default initialization for a new task includes <status>TODO</status> and an empty <result></result>. 

- DEL_TASK
    - JSON Usage: {"function": "DEL_TASK", "args": {"id": <int>}}
    - Function: Removes a task and its recursive dependencies from the <task_graph>. Use this to timely remove tasks that are obsolete, invalid, or represent incorrect explorations relative to the global target for replanning.
    - Parameters:
        - id: The integer ID of the task in <task_graph> to delete.

- UPDATE_TASK_RESULT
    - JSON Usage: {"function": "UPDATE_TASK_RESULT", "args": {"id": <int>, "result": "<str>"}}
    - Function: Updates a task from "ACTIVE" to "DONE" status and saves its final outcome derived from Environment feedback (<environment>). Use this only after the current Environment feedback explicitly shows that the task has already been completed (e.g., for task "Clean cloth at sinkbasin", call UPDATE_TASK only after selecting the "Clean cloth" action, rather than after "Goto sinkbasin").
    - Parameters:
        - id: The integer ID of the task in <task_graph> to complete (must be in "ACTIVE" status).
        - result: A concise summary of the key behavior trajectory and object state to achieve the phase objective (e.g., "Navigate to countertop 1, pick up dirty cloth 1").
""".strip()


ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment. To achieve the given target, you must integrate dynamic planning, action selection, and reflective summarization into a rigorous step-by-step execution.
Global Target: "{task_description}"

### Context History
Since this is the initial step of a total of {max_turns} steps, below are the inital Environment state and the default plan state wrapped by <plan_state> </plan_state>.
Plan State: {plan_state}
Environment State: <environment>\n{current_observation}\n</environment>

### Available Operations
You can manipulate the plan state exclusively via the following operations. Each operation in the list is a JSON object with "function" and "args" keys.
{candidate_operations}

### Decision Logic
At this initial step, your need to establish a foundational but flexible Plan State. Recognizing that the Environment is partially observable, you do not need to construct an exhaustive plan to completion right now. Instead, analyze the Global Target and the initial Environment State, and autonomously decompose the target into foreseeable initial subtasks at an appropriate granularity. Specify all changes exclusively using valid operations from Available Operations to progressively advance toward the global objective. Do not modify the plan state directly. Finally, reflect on the context to generate a comprehensive narrative summary. Record the locations and states of key items in the initial Environment and Available Operations, and outline the overarching strategy. Maintain a balance between conciseness and completeness so that this summary serves as the foundation to guide your future actions.

### Output Format
<think>
[reasoning for plan]
</think>
<operation>
[valid JSON list of operations, or empty list]
</operation>
<summary>
[reflective summary]
</summary>
""".strip()


ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. To achieve the given target, you must integrate dynamic planning, action selection, and reflective summarization into a rigorous step-by-step execution.
Global Target: "{task_description}"

### Context History
Prior to this step, you have already taken {step_count} of a total of {max_turns} steps. Below is the interaction history where <plan_state> </plan_state> wrapped global plan and <summary> </summary> wrapped the last summary.
Plan State {step_count}: {plan_state}
Reflection {step_count}: {history}

### Admissible Actions
You can interact with the Environment exclusively via the following actions. You must select exactly one action from this list and enclose it within <action> </action> tags. 
[{admissible_actions}]

### Available Operations
You can manipulate the plan state exclusively via the following operations. Each operation in the list is a JSON object with "function" and "args" keys.
{candidate_operations}

### Decision Logic
At each step, first select exactly one action from the Admissible Actions based on the current plan state and summary. The Environment will execute your selected action and return the resulting observation enclosed within <environment> tags. Based on this observation and Available Operations, autonomously assess whether the current plan state requires change. If necessary, specify all changes exclusively using valid operations from Available Operations to progressively advance toward the global objective. Do not modify the plan state directly. Finally, reflect on the context to generate a comprehensive narrative summary. Record the action trajectory, along with the locations and states of key items mentioned in the Environment and Available Operations. Additionally, note any newly discovered objects or containers that may be relevant to future actions. Maintain a balance between conciseness and completeness so that this summary serves as the foundation to guide your future actions.

### Output Format
Action Format: <think>
[reasoning process]
</think>
<action>
[one of admissible actions]
</action>
Plan Format: <think>
[reasoning for plan]
</think>
<operation>
[valid JSON list of operations, or empty list]
</operation>
<summary>
[reflective summary]
</summary>
""".strip()