webshop_plan_state_format_desc = """
Within <plan_state>, plan revisions are enclosed within <replan_log> </replan_log> tags, where the details of deleted tasks are wrapped by <log> and </log>. The active workflow is structured as a <task_graph> composed of <task> nodes, each defining its phase objective (<description>, representing a sub-goal phase NOT an atomic action), current progress (<status>: TODO|ACTIVE|DONE), final outcome (<result>), and the list of parent task IDs (<dependence>).
""".strip()

webshop_default_plan_state = """
<plan_state>
   <replan_log></replan_log>
   <task_graph></task_graph>
</plan_state>
""".strip()


webshop_candidate_operations = """
- ADD_TASK
    - JSON Usage: {"function": "ADD_TASK", "args": {"id": <int>, "description": "<str>", "dependence": [<int list>]}}
    - Function: Adds a new task to <task_graph> with an initial "TODO" status. Use multiple calls to progressively decompose task into subtasks with appropriate granularity (e.g., "Search for '3-pack women's cotton underwear black'", "Select options for Black color and Large size", "Filter results by price between $15 and $30"), explicitly defining their execution dependencies.
    - Parameters:
        - id: A unique integer identifier for the new task.
        - description: A concise string describing the phase objective (e.g., "Select options for Black color and Large size", rather than "Click Black").
        - dependence: A list of parent task IDs (e.g., [1, 2]) that this task depends on. Pass empty list [] if independent.
    - Note: The default initialization for a new task includes <status>TODO</status> and an empty <result></result>. 

- DEL_TASK
    - JSON Usage: {"function": "DEL_TASK", "args": {"id": <int>}}
    - Function: Removes a task and its recursive dependencies from the <task_graph>. Use this to timely remove tasks that are obsolete, invalid, or represent incorrect explorations relative to the global target for replanning.
    - Parameters:
        - id: The integer ID of the task in <task_graph> to delete.

- UPDATE_TASK_RESULT
    - JSON Usage: {"function": "UPDATE_TASK_RESULT", "args": {"id": <int>, "result": "<str>"}}
    - Function: Updates a task from "ACTIVE" to "DONE" status and saves its final outcome derived from Environment feedback (<environment>). Use this only after the current Environment feedback explicitly shows that the task has already been completed (e.g., for task "Filter results by price and rating", call UPDATE_TASK only after the observation confirms items matching constraints are visible, rather than after issuing the search action).
    - Parameters:
        - id: The integer ID of the task in <task_graph> to complete (must be in "ACTIVE" status).
        - result: A concise summary of the key decision trajectory and item state to achieve the phase objective (e.g., "Results page scanned (4 items): #1 Hanes Briefs $16.99 rating 4.3 (100% Cotton, Black); #2 Fruit of the Loom Hipster Panties $14.49 rating 4.1 (Cotton Blend, Multi-color); #3 Bali Bikini $22.50 rating 4.6 ( Cotton-Lined, Black); #4 Amazon Essentials Underwear $12.99 rating 4.0 (100% Cotton, Black)").
""".strip()



WEBSHOP_TEMPLATE_NO_HIS = """
You are an expert agent operating in the WebShop E-commerce Simulation Environment. To achieve the given target, you must integrate dynamic planning, action selection, and reflective summarization into a rigorous step-by-step execution.
Global Target: "{task_description}"

### Context History
Since this is the initial step of a total of {max_turns} steps, below are the inital Environment state and the default plan state wrapped by <plan_state> </plan_state>.
Plan State: {plan_state}
Environment State: <environment>\n{current_observation}\n</environment>

### Available Operations
You can manipulate the plan state exclusively via the following operations. Each operation in the list is a JSON object with "function" and "args" keys.
{candidate_operations}

### Decision Logic
At this initial step, your need to establish a foundational but flexible Plan State. Recognizing that the Environment is partially observable (web pages reveal content incrementally), you do not need to construct an exhaustive plan to completion right now. Instead, analyze the constraints and requirements in Global Target and the initial Environment State, and autonomously decompose the target into foreseeable initial subtasks at an appropriate granularity. Specify all changes exclusively using valid operations from Available Operations to progressively advance toward the global objective. Do not modify the plan state directly. Finally, reflect on the context to generate a comprehensive narrative summary. Record the key constraints from the instruction (e.g., price range, color, features), the current page type and visible items/options, and outline the overarching search-and-filter strategy. Maintain a balance between conciseness and completeness so that this summary serves as the foundation to guide your future actions.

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


WEBSHOP_TEMPLATE = """
You are an expert agent operating in the WebShop E-commerce Simulation Environment. To achieve the given target, you must integrate dynamic planning, action selection, and reflective summarization into a rigorous step-by-step execution.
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
At each step, first select exactly one action from the Admissible Actions based on the current plan state and summary. The Environment will execute your selected action and return the resulting observation enclosed within <environment> tags. Based on this observation and Available Operations, autonomously assess whether the current plan state requires change. If necessary, specify all changes exclusively using valid operations from Available Operations to progressively advance toward the global objective. Do not modify the plan state directly. Finally, reflect on the context to generate a comprehensive narrative summary. Record the action trajectory, along with the key item attributes (price, rating, options, features) mentioned in the Environment and how they align with the Global Target constraints. Additionally, note any newly discovered products, search refinements, or option combinations that may be relevant to future decisions. Maintain a balance between conciseness and completeness so that this summary serves as the foundation to guide your future actions.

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