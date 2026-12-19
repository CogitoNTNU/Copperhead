from coppercore.dqn.snake_env import SnakeEnv
from coppercore.training.dqn_harness import train
from ok_dqn.agent.DQN_agent import DQNAgent
from coppercore.dqn.snake_render import RenderedSnakeEnv


width = 17
height = 15
max_steps_no_food = 120
n_steps = 2_000_000
explore_frac = 0.60
window_radius = 3
sample_size = 128
eval_every = 10_000
update_every = 20
buffer_size = 500_000
learning_rate = 0.0003


def make_snake_env():
    return SnakeEnv(
        width=width,
        height=height,
        seed=0,
        max_steps_no_food=max_steps_no_food,
        obs_mode="obs",
        obs_window_radius=window_radius,
    )


def make_video_env():
    return RenderedSnakeEnv(
        width=width,
        height=height,
        seed=0,
        max_steps_no_food=max_steps_no_food,
        obs_mode="obs",
        render_mode="rgb_array",
        obs_window_radius=window_radius,
    )


def main():
    env = make_snake_env()
    n_actions = env.n_actions
    state_dim = env.obs_dim

    dqn_agent = DQNAgent(
        action_space=n_actions,
        state_dim=state_dim,
        buffer_size=buffer_size,
        sample_size=sample_size,
        n_steps=n_steps,
        explore_frac=explore_frac,
        learning_rate=learning_rate,
        update_every=update_every,
        huber=True,
    )

    train(
        dqn_agent,
        make_snake_env,
        n_steps=n_steps,
        eval_every=10_000,
        group="OK",
        name="OK-dqn-snake",
        config={"alpha": dqn_agent.optimizer.learning_rate, "gamma": dqn_agent.gamma},
        make_video_env=make_video_env,
    )


if __name__ == "__main__":
    main()
