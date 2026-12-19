# Copperhead

<p align="center">
  <img src="docs/images/copperhead-ikon.png" width="38%" alt="Copperhead logo" />
</p>

Copperhead is a reinforcement learning project aimed at teaching agents to play Snake well — built from scratch in Python and NumPy. Rather than relying on high-level deep learning frameworks like PyTorch or TensorFlow, we implemented neural networks, backpropagation, optimizers, replay buffers, Q-learning, Deep Q-Networks (DQN), and the Snake environment itself from the ground up.

## About us

We are a project group within the student organization [Cogito](https://www.cogitontnu.no/) at NTNU (Norwegian University of Science and Technology). Our group of six worked on Copperhead throughout the fall of 2026 through introductory presentations, pair-programming sessions, and a collaborative hackathon.

## Motivation

This project was created to build a deep, hands-on understanding of how neural networks, tabular Q-learning, and Deep Q-Networks actually work under the hood — and to have fun in the process. Implementing backpropagation, optimizers, and DQN stabilization tricks directly in NumPy forces you to understand every gradient and failure mode, instead of treating them as black boxes. Along the way, we also built our own Snake environment and visualization tools so we could inspect both what the agent sees and how its strategy evolves over training.

## Installation

Clone the repository:

```sh
git clone https://github.com/CogitoNTNU/Copperhead.git
```

Navigate into the project folder:

```sh
cd Copperhead
```

Install the dependencies (using [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12+):

```sh
uv sync --all-packages
```

If everything went well, you can watch a random agent play Snake in the terminal:

```sh
uv run python -m coppercore.dqn.run_random_snake
```

## Project structure

Copperhead is organized as a `uv` workspace split between shared core code and individual/pair experiments:

- **`packages/coppercore`** — Shared library built by the team: the custom Snake environment (`SnakeEnv`), Pygame renderer and GIF recorder (`RenderedSnakeEnv`), replay buffer, YAML-driven neural network builder (`model_driven_nn`), `SGD` / `ADAM` optimizers, model/optimizer checkpointing, and the shared training/evaluation harness (`dqn_harness`).
- **`packages/coppercollab`** — A from-scratch NumPy neural network built collaboratively during our team hackathon.
- **`projects/`** — Personal and pair-programmed sandboxes where each team member explored their own neural network, Q-learning, and DQN implementations (`even`, `frederik`, `kristian`, `oskar`, `pragathi`, `seyon`, and `ok_DQN` by Oskar & Kristian).
- **`notebooks/`** — Exploratory notebooks (such as `q_learning.ipynb`).

## Training

### How to train

Experiments log training curves, evaluation returns, and episode GIFs to Weights & Biases by default. To run locally without a W&B login, prefix any command with `WANDB_MODE=disabled`.

For example, to train Oskar & Kristian's tabular Q-learning or DQN Snake agents:

```sh
# Tabular Q-learning on Snake
WANDB_MODE=disabled uv run python -m ok_dqn.run_QL_snake

# DQN on a 17x15 Snake board
WANDB_MODE=disabled uv run python -m ok_dqn.run_dqn_snake
```

Or to try other member implementations, such as Frederik's Double DQN agent:

```sh
WANDB_MODE=disabled uv run python -m frederik.dqn_snake
```

### From Q-tables to DQN

We started by verifying our from-scratch neural networks on MNIST and building tabular Q-learning agents for CartPole and Snake. For tabular Snake, we compressed the board into an **8-bit integer state** (4 danger bits around the head + 4 bits indicating the direction of the apple, giving 256 discrete states). Lookup tables learn quickly in tiny state spaces, but they cannot generalize and become impractical as soon as the agent needs more information about its own body.

To scale up, we replaced the Q-table with our NumPy neural network. As expected, naive neural Q-learning does not converge on its own — getting DQN to actually learn Snake required both algorithmic stabilization and careful state design:

- **Experience replay & minibatching:** Sampling random minibatches from a replay buffer breaks the correlation between consecutive game frames.
- **Target network & soft updates:** Using a separate target network (updated via frozen syncs or Polyak averaging) prevents the moving-target instability of bootstrapping Q-values from a constantly shifting network.
- **Loss & optimization:** Huber loss, Kaiming weight initialization, and Adam with learning-rate decay kept updates stable over millions of steps.
- **State representation:** Instead of feeding a raw full-board grid into an MLP, the agent observes a **head-centered local window** (dangers and apples), the snake's heading and direction to the apple, its relative length, and **1-step lookahead flood-fill features** (whether each candidate move leads into a dead end or keeps the tail reachable).
- **Reward shaping:** As the snake grows long, naive step penalties can make dying look preferable to taking a long path to the apple. Scaling step/trap penalties with snake length and penalizing moves that cut off the tail helped the agent survive late-game boards.

## Results

On a standard **17 × 15 (255-tile) Snake board**, Oskar & Kristian's NumPy DQN agent (`projects/ok_DQN`) learned to fill the entire board — achieving a **255-tile full-board run**:

<table align="center">
  <tr>
    <td align="center">
      <img src="docs/images/255_start.gif" width="240" alt="Start of 255 Snake run" /><br />
      <b>Start of episode</b>
    </td>
    <td align="center">
      <img src="docs/images/255_mid.gif" width="240" alt="Middle of 255 Snake run" /><br />
      <b>Middle of episode</b>
    </td>
    <td align="center">
      <img src="docs/images/255_end.gif" width="240" alt="End of 255 Snake run" /><br />
      <b>End of episode</b>
    </td>
  </tr>
</table>

<p align="center">
  <b>Figure 1:</b> Start, middle, and end of a 255-tile (17 × 15) Snake run played by our from-scratch NumPy DQN agent.
</p>

Early in the episode, the agent goes straight for apples aggressively. As the snake fills most of the board, the flood-fill and tail-reachability features allow it to coil tightly, avoid trapping itself in dead ends, and clear the remaining tiles cleanly.

## Visualisation

`coppercore` includes a custom Pygame renderer (`RenderedSnakeEnv` in `packages/coppercore/src/coppercore/dqn/snake_render.py`) that runs headless by default so training scripts can record evaluation episodes as GIFs on servers without a display. Setting `SDL_VIDEODRIVER=""` opens a live window (`render_mode="human"`).

For YAML-defined networks built with `coppercore.model_driven_nn`, you can also export architecture diagrams from the command line:

```sh
uv run network-graph projects/even/networks/v1.yaml network.svg
```

## Add your own agent

The Snake environment uses a Gymnasium-style `reset` / `step` API and pairs with the shared training harness in `coppercore.training.dqn_harness`. Implement an agent with `act(obs, greedy=False)` and `observe(obs, action, reward, next_obs, terminated)` methods and pass it into `train(...)`.

See the [Snake environment README](packages/coppercore/src/coppercore/dqn/README.md) for the full observation modes, rules, and reward configuration.

## Testing & docs

To run the test suite from the repository root:

```sh
uv run --all-packages pytest --doctest-modules --cov=coppercore
```

To preview the MkDocs site locally:

```sh
uv run --all-packages --group docs mkdocs serve
```

## Additions for future projects

- **Convolutional layers in NumPy:** Implement `Conv2D` so the agent can learn directly from the full 2D grid without handcrafted local-window or flood-fill features.
- **Parallel environments & GPU acceleration:** Vectorize episode rollouts or port the NumPy backend to speed up multi-million-step training runs.
- **Rainbow DQN extensions:** Add Prioritized Experience Replay (PER), Dueling DQN, and n-step returns on top of the existing replay buffer and harness.
- **Policy-gradient methods:** Implement REINFORCE or PPO from scratch and compare sample efficiency and late-game survival against DQN on the same Snake environment.
- **Full training resume:** Extend the existing network and optimizer checkpointing to also save replay buffer state, target network weights, and RNG state.

## Acknowledgments

- Mnih et al., [*Playing Atari with Deep Reinforcement Learning*](https://arxiv.org/abs/1312.5602) (2013) and [*Human-level control through deep reinforcement learning*](https://www.nature.com/articles/nature14236) (2015) — the foundational DQN papers.
- van Hasselt et al., [*Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461) (2015) — addressing Q-value overestimation.
- Sutton & Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) — core Q-learning and temporal-difference theory.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
