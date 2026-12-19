# Copperhead

<div align="center">

![GitHub Workflow Status (with event)](https://img.shields.io/github/actions/workflow/status/CogitoNTNU/Copperhead/ci.yml)
![GitHub top language](https://img.shields.io/github/languages/top/CogitoNTNU/Copperhead)
![GitHub language count](https://img.shields.io/github/languages/count/CogitoNTNU/Copperhead)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Project Version](https://img.shields.io/badge/version-0.0.1-blue)](https://img.shields.io/badge/version-0.0.1-blue)

<img src="docs/images/copperhead-ikon.png" width="38%" alt="Copperhead logo" style="display: block; margin-left: auto; margin-right: auto;">

**Teaching agents to master Snake with neural networks, Q-learning, and DQN — built from scratch in NumPy.**

</div>

<details>
<summary><b>📋 Table of contents</b></summary>

- [Copperhead](#copperhead)
  - [Demo](#demo)
  - [About the Experiment](#about-the-experiment)
  - [How It Works](#how-it-works)
  - [Repository Structure](#repository-structure)
  - [Getting Started](#getting-started)
  - [Running the Experiments](#running-the-experiments)
  - [Checkpointing & Serialization](#checkpointing--serialization)
  - [Testing & Documentation](#testing--documentation)
  - [Team](#team)
  - [License](#license)

</details>

## Demo

Our from-scratch NumPy DQN agent clearing a **17 × 15 (255-tile) Snake board** — start, middle, and end of the 255 run:

<table align="center">
  <tr>
    <td align="center">
      <img src="docs/images/255_start.gif" width="240" alt="Start of 255 Snake episode"/><br/>
      <sub><b>Start of episode</b></sub>
    </td>
    <td align="center">
      <img src="docs/images/255_mid.gif" width="240" alt="Middle of 255 Snake episode"/><br/>
      <sub><b>Middle of episode</b></sub>
    </td>
    <td align="center">
      <img src="docs/images/255_end.gif" width="240" alt="End of 255 Snake episode"/><br/>
      <sub><b>End of episode</b></sub>
    </td>
  </tr>
</table>

## About the Experiment

**Copperhead** is a [Cogito NTNU](https://www.cogitontnu.no/) project focused on understanding deep learning and reinforcement learning from first principles. Instead of relying on PyTorch or TensorFlow, we built every core component ourselves using **Python and NumPy**:

- **Neural networks & backpropagation** — linear layers, ReLU activations, Kaiming initialization, YAML-defined architectures, and custom `SGD` and `Adam` optimizers.
- **A custom Snake environment** — Gymnasium-style `reset`/`step` interface with headless Pygame rendering and automatic GIF capture.
- **Reinforcement learning agents** — progressing from random baselines and tabular Q-learning to Deep Q-Networks (DQN / Double DQN).

## How It Works

The project evolved through four stages:

1. **From-Scratch Neural Networks (MNIST):**
   We first built and validated our NumPy neural network implementations and optimizers on MNIST, including a YAML-driven model builder (`coppercore.model_driven_nn`) with graph export utilities (`network-graph`, `network-flatten`).
1. **Custom Snake Environment (`coppercore.dqn`):**
   We implemented our own configurable Snake board, reward hooks, observation modes, and renderer. See the [Snake environment README](packages/coppercore/src/coppercore/dqn/README.md) for environment internals.
1. **Tabular Q-Learning:**
   Using an **8-bit discrete state representation** (4 danger bits + 4 apple-direction bits → 256 states), we trained Q-table agents with ε-greedy exploration and temporal-difference updates on CartPole and Snake. While fast on tiny state spaces, lookup tables cannot generalize and explode in size as richer board information is added.
1. **Deep Q-Network (DQN):**
   Replacing the Q-table with our NumPy neural network required two core DQN fixes plus careful state and reward engineering:
   - **Stability:** An **experience replay buffer** with minibatching to decorrelate transitions, a **target network** (frozen / Polyak soft updates) to eliminate moving-target divergence, **Huber loss**, and learning-rate decay.
   - **State representation:** Instead of feeding the raw board, the agent sees a **head-centered local window** (dangers and apples), snake heading and apple direction, relative snake length, and **1-step lookahead flood-fill features** (dead-end detection and tail reachability).
   - **Reward shaping:** Length-aware step/trap shaping so a long snake avoids cutting itself off from its tail rather than preferring an early death.

## Repository Structure

Copperhead is organized as a [`uv`](https://docs.astral.sh/uv/) workspace:

```text
Copperhead/
├── packages/
│   ├── coppercore/     # Shared core: Snake env, renderer, replay buffer, NN/YAML builder, optimizers, training harness
│   └── coppercollab/   # Collaborative from-scratch NumPy neural network implementation
├── projects/
│   ├── ok_DQN/         # Tabular Q-learning & DQN agents for Snake (17×15 255 run) and CartPole
│   ├── frederik/       # Double DQN, Q-table Snake, and state visualization scripts
│   ├── even/           # YAML-defined network architectures
│   ├── kristian/       # Custom NN and Adam optimizer experiments
│   ├── oskar/          # Custom NN, MNIST, and RL experiments
│   ├── pragathi/       # Member experiments
│   └── seyon/          # Member experiments
├── notebooks/          # Exploratory notebooks (e.g., q_learning.ipynb)
└── docs/               # MkDocs site and demo assets
```

## Getting Started

### Prerequisites

- **Git** — [Download Git](https://git-scm.com/downloads)
- **Python 3.12+** — [Download Python](https://www.python.org/downloads/)
- **uv** — [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

### Installation

```sh
git clone https://github.com/CogitoNTNU/Copperhead.git
cd Copperhead
uv sync --all-packages
```

For contributors setting up pre-commit hooks:

```sh
uv run pre-commit install
```

## Running the Experiments

> **Note on Weights & Biases:** Training scripts log metrics and GIFs to W&B by default. To run locally without a W&B account, prefix commands with `WANDB_MODE=disabled`.

- **Watch a random agent play Snake:**

  ```bash
  uv run python -m coppercore.dqn.run_random_snake
  ```

- **Train the tabular Q-learning agent on Snake:**

  ```bash
  WANDB_MODE=disabled uv run python -m ok_dqn.run_QL_snake
  ```

- **Train the DQN agent on Snake (17 × 15 board):**

  ```bash
  WANDB_MODE=disabled uv run python -m ok_dqn.run_dqn_snake
  ```

- **Train the Double DQN agent on Snake (10 × 10 board):**

  ```bash
  WANDB_MODE=disabled uv run python -m frederik.dqn_snake
  ```

- **Train a YAML-defined NumPy network on MNIST:**

  ```bash
  uv run python -m coppercore.training.run_mnist --network projects/even/networks/v1.yaml --no-wandb
  ```

## Checkpointing & Serialization

<details>
<summary><b>💾 Network & Optimizer Serialization Reference</b></summary>

Copperhead supports exporting YAML network architectures, saving learned weights as `.npz` arrays, saving full-model directory checkpoints, and persisting `ADAM` / `SGD` optimizer state.

#### Saving & loading models

```python
from coppercore.model_driven_nn.construction import Loader
from coppercore.model_driven_nn.network import Network

# Full model (architecture + weights)
network.save_model("models/my-network")
network = Network.load_model("models/my-network")

# Architecture only (does not preserve trained weights)
network.save_architecture("architecture.yaml")
network = Loader().load("architecture.yaml")

# Weights only
network.save_weights("weights.npz")
network.load_weights("weights.npz")
```

#### Saving & restoring optimizer state

```python
from coppercore.model_driven_nn.network import Network
from coppercore.optimizer.adam import ADAM

# Save
network.save_model("checkpoints/network")
optimizer.save_state("checkpoints/optimizer")

# Restore (pass the restored network so moment tensors map to the right parameters)
network = Network.load_model("checkpoints/network")
optimizer = ADAM()
optimizer.load_state("checkpoints/optimizer", network)

# In-memory state dict operations
state = optimizer.state_dict()
optimizer.load_state_dict(state)
```

- **Saved:** Optimizer hyperparameters, `time_step`, and first/second moment arrays for all named parameters.
- **Not saved:** Replay buffer history, DQN target network weights, environment state, RNG state, or training-loop counters.

</details>

## Testing & Documentation

Run the test suite from the repository root:

```bash
uv run --all-packages pytest --doctest-modules --cov=coppercore
```

To build and preview the MkDocs documentation locally at [http://127.0.0.1:8000/](http://127.0.0.1:8000/):

```bash
uv run --all-packages --group docs mkdocs serve
```

The latest deployed docs from `main` are available on GitHub Pages at [https://cogitontnu.github.io/Copperhead/](https://cogitontnu.github.io/Copperhead/).

## Team

Built with love at **Cogito NTNU**. Thank you to everyone who contributed to the project!

<!-- Add team GitHub avatars/links here if desired -->

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
