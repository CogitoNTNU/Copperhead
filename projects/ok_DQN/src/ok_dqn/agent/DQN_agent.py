from coppercollab.mnist_nn import Sequential, Linear, ReLU
from coppercore.optimizer.adam import ADAM
from coppercore.buffer import ReplayBuffer
import numpy as np

import copy


# make network
rng = np.random.default_rng(seed=0)
# We send in 1 number defined as the state


class DQNAgent:
    def __init__(
        self,
        state_dim,
        action_space,
        buffer_size,
        sample_size,
        n_steps=50_000,
        explore_frac=0.5,
        learning_rate=0.0005,
        update_every=1000,
        train_freq=4,
        huber: bool = False,
    ):
        self.eps = 1
        self.action_space = action_space
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_size, obs_shape=(state_dim,), obs_dtype=np.float32
        )
        self.c = update_every  # steps requiered to update self.c
        self.sample_size = sample_size
        self.buffer_size = buffer_size
        self.total_steps = 0  # to coun
        self.gamma = 0.99

        self.train_freq = train_freq

        # for linear eps decay
        self.eps_start = 1.0
        self.eps_end = 0.001
        self.decay_steps = (
            n_steps * explore_frac
        )  # decay for explore_frac% of training, linearly

        self.learning_rate = learning_rate

        self.optimizer = ADAM(learning_rate=self.learning_rate)
        self.network = Sequential(
            Linear(state_dim, 128, rng, kaiming=True),
            ReLU(),
            Linear(128, 128, rng, kaiming=True),
            ReLU(),
            Linear(128, action_space, rng, kaiming=True),
        )
        self.optimizer.parameters = self.network.params()
        # here we need deepcopy because sequential references other objects
        self.target_network = copy.deepcopy(self.network)
        self.huber = huber

        self.n_steps = n_steps

    """Agent procedure"""

    def act(self, state, greedy: bool = False):  # eps greedy exploration
        num = rng.random()
        if not greedy and num < self.eps:
            return rng.integers(self.action_space)
        else:
            return self.get_action(state)

    def observe(self, state, action, reward, next_state, terminated):
        self.total_steps += 1
        metrics = None
        # as snake gets long and loses reward per step it can be better off dyuing than surviving for apple
        if not terminated and reward < 0:
            reward = reward * (1.0 - 0.3 * state[-1])
            # pealize choosing a move that cuts the snake off from fail, when it could be avoided
            if state[-5 + action] == 0.0 and np.max(state[-5:-1]) > 0.0:
                reward -= 0.20 * state[-1]
            # encourage safe shortcuts when tain reachable
            elif (
                state[-5 + action] == 1.0
                and np.dot(state[-13:-11], next_state[-11:-9]) > 0
            ):
                reward += 0.005

        self.save_transition(state, action, reward, next_state, terminated)
        if self.total_steps % self.train_freq == 0:
            metrics = self.gradient_step()  # gradient step every 4 observe calls. to avoid overfitting and get faster learning

        if self.total_steps % self.c == 0:
            self.copy_weights()

        if self.total_steps % self.train_freq == 0:
            fraction = min(1.0, self.total_steps / self.decay_steps)
            # decay exploration epsilon
            self.eps = self.eps_start - fraction * (self.eps_start - self.eps_end)
            # decay learning rate
            lr_frac = min(1.0, self.total_steps / self.n_steps)
            self.optimizer.learning_rate = self.learning_rate * (1.0 - 0.85 * lr_frac)
        return metrics

    """Helper functions"""

    def get_action(self, state):
        return np.argmax(self.network.forward(state))

    def save_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def get_logit(self, state):
        logit = self.network.forward(state)
        return logit

    def gradient_step(self):
        # Sample minibatch
        # first check if possible to sample
        if not self.replay_buffer.can_sample(self.sample_size):
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.sample_size, rng
        )

        max_next_q = np.max(self.target_network.forward(next_states), axis=1)
        td_target = rewards + self.gamma * max_next_q * (1 - dones)

        Q = self.network.forward(states)

        target_Q = Q.copy()
        target_Q[np.arange(self.sample_size), actions] = td_target
        # compute loss and do backward + optimizer
        if self.huber:
            loss, grad = self.huber_loss(Q, target_Q)
        else:
            loss, grad = self.mse_loss(Q, target_Q)
        self.network.backward(grad)
        self.optimizer.step()

        # logging
        log = {
            "loss": float(loss),
            "mean_q": float(np.mean(Q)),
            "max_q": float(np.max(Q)),
            "eps": float(self.eps),
        }
        return log

    def copy_weights(self, tau: float = 0.005):
        for target_param, network_param in zip(
            self.target_network.params(), self.network.params()
        ):
            # fine with .copy() here bc target_param.data is of ints, not list of other objects
            target_param.data = (
                1.0 - tau
            ) * target_param.data + tau * network_param.data
            # soft target updates, polyak averagin
            # smoother updates, blen 0.5% of online network into target every gradient step

    def mse_loss(self, Q, Q_target):
        return np.mean((Q - Q_target) ** 2), 2 * (Q - Q_target) / len(Q)

    def huber_loss(self, Q, Q_target):
        diff = Q - Q_target
        abs_diff = np.abs(diff)
        loss = np.where(abs_diff <= 1, 0.5 * diff**2, abs_diff - 0.5)
        grad = np.clip(diff, -1.0, 1.0) / len(Q)
        return np.mean(loss), grad

    @property
    def params(self) -> dict:
        return {f"p{i}": p.data for i, p in enumerate(self.network.params())}
