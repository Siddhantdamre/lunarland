"""The notebook's DQN agent as a script, with seeds, a held-out greedy evaluation and flight recordings.

The network, hyperparameters, replay memory, agent and training loop are copied
from Copy_of_Deep_Q_Learning_for_Lunar_Landing_Completedcode.ipynb. What is new:

* --seed seeds Python, NumPy, PyTorch and the environment, so a run can be repeated.
* After the notebook's stopping rule fires ("100-episode training average >= 200"),
  the saved checkpoint is evaluated GREEDILY on --eval-episodes fresh episodes whose
  seeds (10_000 + i) never appear in training. That is the number the notebook's
  "solved" message stands in for but never measures.
* Each evaluation episode is classified (landed / crashed or left the screen / timed
  out) and a few are recorded as world-coordinate trajectories for docs/index.html.

Usage:
    python dqn_lunar.py --seed 0 --out results/seed0.json
    python dqn_lunar.py --seed 0 --max-episodes 5 --eval-episodes 2 --out /tmp/smoke.json   # smoke test
"""
import argparse
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------- notebook code
class Network(nn.Module):
    def __init__(self, state_size, action_size, seed=42):
        super(Network, self).__init__()
        # Note: as in the notebook, this re-seeds torch's global RNG with 42, so every
        # network (local and target, every run) starts from identical weights.
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


learning_rate = 5e-4
minibatch_size = 100
discount_factor = 0.99
replay_buffer_size = int(1e5)
interpolation_parameter = 1e-3


class ReplayMemory(object):
    def __init__(self, capacity):
        self.device = torch.device("cpu")
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)  # notebook: list + del memory[0]; same contents, O(1)

    def push(self, event):
        self.memory.append(event)

    def sample(self, batch_size):
        experiences = random.sample(self.memory, k=batch_size)
        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float()
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).long()
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float()
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float()
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float()
        return states, next_states, actions, rewards, dones


class Agent:
    def __init__(self, state_size, action_size):
        self.action_size = action_size
        self.local_qnetwork = Network(state_size, action_size)
        self.target_qnetwork = Network(state_size, action_size)
        self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr=learning_rate)
        self.memory = ReplayMemory(replay_buffer_size)
        self.t_step = 0

    def step(self, state, action, reward, next_state, done):
        self.memory.push((state, action, reward, next_state, done))
        self.t_step = (self.t_step + 1) % 4
        if self.t_step == 0 and len(self.memory.memory) > minibatch_size:
            self.learn(self.memory.sample(100), discount_factor)

    def act(self, state, epsilon=0.0):
        state = torch.from_numpy(state).float().unsqueeze(0)
        self.local_qnetwork.eval()
        with torch.no_grad():
            action_values = self.local_qnetwork(state)
        self.local_qnetwork.train()
        if random.random() > epsilon:
            return int(np.argmax(action_values.cpu().data.numpy()))
        return random.choice(np.arange(self.action_size))

    def learn(self, experiences, discount_factor):
        states, next_states, actions, rewards, dones = experiences
        next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + (discount_factor * next_q_targets * (1 - dones))
        q_expected = self.local_qnetwork(states).gather(1, actions)
        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        for tp, lp in zip(self.target_qnetwork.parameters(), self.local_qnetwork.parameters()):
            tp.data.copy_(interpolation_parameter * lp.data + (1.0 - interpolation_parameter) * tp.data)


# ---------------------------------------------------------------- evaluation
def outcome(last_reward, terminated, truncated):
    """LunarLander ends with +100 when the lander comes to rest, -100 on a crash or leaving the screen."""
    if truncated and not terminated:
        return "timeout"
    return "landed" if last_reward > 50 else "crashed"


def run_episode(env, agent, seed, record=False, max_steps=1000):
    state, _ = env.reset(seed=seed)
    u = env.unwrapped
    total, frames = 0.0, []
    terminated = truncated = False
    reward = 0.0
    for _ in range(max_steps):
        action = agent.act(state)  # greedy: epsilon = 0
        if record:
            p = u.lander.position
            frames.append([round(p.x, 3), round(p.y, 3), round(float(u.lander.angle), 4),
                           int(u.legs[0].ground_contact), int(u.legs[1].ground_contact), int(action)])
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    ep = {"seed": seed, "score": round(total, 2), "steps": len(frames) if record else None,
          "outcome": outcome(reward, terminated, truncated)}
    if record:
        ep["terrain"] = [[round(float(x), 3), round(float(y), 3)] for poly in u.sky_polys for (x, y) in poly[:2]]
        ep["helipad"] = [u.helipad_x1, u.helipad_x2, round(float(u.helipad_y), 3)]
        ep["frames"] = frames
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=2000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--record", type=int, default=3, help="evaluation episodes to record per outcome")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = gym.make("LunarLander-v3")
    agent = Agent(env.observation_space.shape[0], env.action_space.n)

    # Training loop: as in the notebook (epsilon schedule, 1000-step cap, stop at 100-avg >= 200).
    epsilon, scores, window = 1.0, [], deque(maxlen=100)
    solved_at = None
    t0 = time.time()
    for episode in range(1, args.max_episodes + 1):
        state, _ = env.reset(seed=args.seed * 100_000 + episode)
        score = 0.0
        for _ in range(1000):
            action = agent.act(state, epsilon)
            next_state, reward, done, _, _ = env.step(action)
            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            if done:
                break
        scores.append(round(score, 2))
        window.append(score)
        epsilon = max(0.01, 0.995 * epsilon)
        if episode % 100 == 0:
            print(f"seed {args.seed} episode {episode} avg {np.mean(window):.1f} ({time.time() - t0:.0f}s)", flush=True)
        if np.mean(window) >= 200.0:
            solved_at = episode
            break

    train_avg = float(np.mean(window))
    # Held-out greedy evaluation of the checkpoint the notebook would have saved.
    evals, recorded, counts = [], [], {}
    for i in range(args.eval_episodes):
        ep = run_episode(env, agent, 10_000 + i)
        if counts.get(ep["outcome"], 0) < args.record:
            ep = run_episode(env, agent, 10_000 + i, record=True)  # deterministic replay with recording
            counts[ep["outcome"]] = counts.get(ep["outcome"], 0) + 1
            recorded.append(ep)
        evals.append({k: ep[k] for k in ("seed", "score", "outcome")})

    eval_scores = [e["score"] for e in evals]
    out = {
        "seed": args.seed,
        "solved_at_episode": solved_at,
        "notebook_message_episode": None if solved_at is None else solved_at - 100,
        "train_window_avg_at_stop": round(train_avg, 2),
        "epsilon_at_stop": round(epsilon, 4),
        "train_scores": scores,
        "eval": {
            "episodes": len(evals),
            "mean": round(float(np.mean(eval_scores)), 2) if evals else None,
            "share_ge_200": round(float(np.mean([s >= 200 for s in eval_scores])), 3) if evals else None,
            "outcomes": {k: sum(e["outcome"] == k for e in evals) for k in ("landed", "crashed", "timeout")},
            "scores": eval_scores,
        },
        "recordings": recorded,
        "wall_seconds": round(time.time() - t0, 1),
        "versions": {"gymnasium": gym.__version__, "torch": torch.__version__.split("+")[0]},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(json.dumps({k: out[k] for k in ("seed", "solved_at_episode", "train_window_avg_at_stop")} | {"eval": {k: v for k, v in out["eval"].items() if k != "scores"}}))


if __name__ == "__main__":
    main()
