# TopoAgent

**TopoAgent: Endogenous Memory Management with Topology-Aware Reinforcement Learning for Long-Horizon Language Agents**

TopoAgent is an endogenous memory management framework built on top of [`verl`](https://github.com/volcengine/verl) and [`verl-agent`](https://github.com/langfengQ/verl-agent). A unified policy jointly performs environment interaction and hierarchical memory revision—maintaining a structured Directed Acyclic Graph (DAG) task plan as long-term memory and a reflective summary as short-term working memory—optimized with **TopoGRPO** (topology-aware credit assignment, in-task lifecycle decay, and cognitive-grouped advantage estimation).

<p align="center">
  <img src="assets/overview.png" width="95%" alt="Overview of TopoAgent and TopoGRPO">
</p>

## Repository Structure

```text
TopoAgent/
├── agent_system/
│   ├── environments/
│   │   ├── env_manager.py              # Environment managers (ALFWorld, WebShop, Search QA)
│   │   ├── env_package/                # Environment wrappers & action projections
│   │   └── prompts/                    # Task-specific prompt templates (alfworld, webshop, search)
│   ├── memory/                         # Hierarchical plan state & working memory manager
│   ├── multi_turn_rollout/
│   │   ├── task.py                     # TaskGraphManager (XML schema & deterministic executor)
│   │   ├── credit_allocator.py         # Operation dependency graph & topological credit assignment
│   │   ├── rollout_loop.py             # Multi-turn rollout collector for Search QA
│   │   ├── interactive_rollout_loop.py # Multi-turn rollout collector for ALFWorld & WebShop
│   │   └── utils.py                    # Operation parsing, static/dynamic validation utilities
│   └── reward_manager/                 # Episode reward manager
├── verl/
│   └── trainer/
│       ├── main_ppo.py                 # Unified RL training entry point
│       ├── config/                     # Hydra training configurations
│       └── ppo/
│           ├── topo_algos.py           # TopoGRPO cognitive-grouped advantage estimation
│           ├── ray_trainer.py          # PPO/GRPO trainer for Search QA
│           ├── interactive_ray_trainer.py # PPO/GRPO trainer for ALFWorld & WebShop
│           └── core_algos.py           # Standard RL policy optimization objectives
└── examples/
    ├── data_preprocess/                # Dataset preparation scripts
    ├── grpo_trainer/                   # Training launch scripts (ALFWorld, WebShop, Search QA)
    └── search/                         # Local E5 dense retriever server & download scripts
```

## Installation

TopoAgent extends `verl-agent` (based on `verl`). First install `verl` and its dependencies (PyTorch, vLLM, Ray, Hydra), then install this package in editable mode:

```bash
pip install -e .
```

### Environment Setup

1. **ALFWorld**: Follow the official [ALFWorld](https://github.com/alfworld/alfworld) installation instructions and download the text-world game data.
2. **WebShop**: Follow the [WebShop](https://github.com/princeton-nlp/WebShop) setup instructions to install dependencies and build the Lucene search index.
3. **Search-Augmented QA**: Download the Wikipedia corpus and E5 index following [Search-R1](https://github.com/PeterGriffinJin/Search-R1), and start the local retrieval server:

```bash
bash examples/search/retriever/retrieval_launch.sh
```

## Data Preparation

- **ALFWorld & WebShop**: The training scripts automatically run `examples/data_preprocess/prepare.py` to generate dummy parquet indices matching the rollout batch size.
- **Search QA (NQ & HotpotQA)**:

```bash
python3 examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir ~/data/searchR1_processed_direct
```

## Training

Set the model checkpoint path (`BASE_MODEL`), dataset paths (`TRAIN_DATA`, `VAL_DATA`), and logging variables (`WAND_PROJECT`, `EXPERIMENT_NAME`), then launch TopoGRPO training with the corresponding script:

### ALFWorld

```bash
export BASE_MODEL=/path/to/sft_checkpoint
export TRAIN_DATA=~/data/verl-agent/text/train.parquet
export VAL_DATA=~/data/verl-agent/text/test.parquet
export WAND_PROJECT=topoagent
export EXPERIMENT_NAME=topoagent_alfworld

bash examples/grpo_trainer/run_alfworld.sh
```

### WebShop

```bash
export BASE_MODEL=/path/to/sft_checkpoint
export TRAIN_DATA=~/data/verl-agent/text/train.parquet
export VAL_DATA=~/data/verl-agent/text/test.parquet
export WAND_PROJECT=topoagent
export EXPERIMENT_NAME=topoagent_webshop

bash examples/grpo_trainer/run_webshop.sh
```

### Search-Augmented QA

```bash
export BASE_MODEL=/path/to/sft_checkpoint
export TRAIN_DATA=~/data/searchR1_processed_direct/train.parquet
export VAL_DATA=~/data/searchR1_processed_direct/test.parquet
export WAND_PROJECT=topoagent
export EXPERIMENT_NAME=topoagent_search

bash examples/grpo_trainer/run_search.sh
```

## Acknowledgements

This codebase is built upon [veRL](https://github.com/volcengine/verl), [verl-agent (GiGPO)](https://github.com/langfengQ/verl-agent), and [Search-R1](https://github.com/PeterGriffinJin/Search-R1).
