# Snake AI with PyTorch — Reinforcement Learning Project

An AI agent learns to play Snake using **Deep Q-Learning (DQN)**. The project builds a full reinforcement learning pipeline from scratch with **Pygame** (game environment) and **PyTorch** (neural network). It is inspired by the CS 188 (Berkeley) approach to RL and the popular Python Engineer tutorial series.

The agent observes an 11-dimensional state, chooses one of three relative moves (straight, right, left), receives shaped rewards, and improves over thousands of self-play games.

---

## What This Project Does

| Component | Role |
|-----------|------|
| `game.py` | Snake environment for the AI — physics, collisions, rewards, loop prevention |
| `agent.py` | RL agent — state extraction, epsilon-greedy policy, experience replay |
| `model.py` | Neural Q-network and Bellman-equation trainer |
| `helper.py` | Live training score plot |
| `snake_game_human.py` | Human-playable Snake (keyboard controls) |
| `model/model.pth` | Saved weights for the best-performing agent |

---

## AI Concepts Used

- **Markov Decision Process (MDP)** — states, actions, rewards, transitions
- **Q-Learning** — learn action values \(Q(s,a)\)
- **Deep Q-Network (DQN)** — neural network approximates the Q-function
- **Epsilon-greedy exploration** — balance random moves vs. learned policy
- **Experience replay** — store transitions and sample mini-batches for stable training
- **Discount factor (\(\gamma\))** — weight future rewards
- **Reward shaping** — step penalties and loop penalties guide better behavior

---

## Loop Prevention (Anti-Stuck Logic)

Early training often produces snakes that circle endlessly and crash into their own body. `game.py` includes lightweight **reward shaping** to discourage this:

1. **Step penalty (`-0.1`)** — each move costs a little, so wandering is worse than going straight to food.
2. **Revisit penalty (`-2`)** — if the head returns to a cell it already visited since the last food eaten, extra penalty is applied.
3. **Oscillation detection (`-3`)** — if the last 8 head positions use only 1–2 cells (tight back-and-forth loop), extra penalty is applied.
4. **Shorter episode cap** — games end after `50 × snake_length` frames (was `100 ×`) so unproductive loops terminate sooner.

Position history resets when food is eaten, so legitimate re-pathing after growth is still allowed.

---

## Requirements

- Python 3.8+
- [PyTorch](https://pytorch.org/)
- [Pygame](https://www.pygame.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- `arial.ttf` font (used by Pygame; on some systems you may switch to `SysFont` in the source)

```bash
pip install torch pygame numpy matplotlib ipython
```

---

## How to Run

### Train the AI

```bash
python agent.py
```

A Pygame window shows the snake learning. The terminal prints game number, score, and record. A matplotlib chart updates after each game. The best model is saved to `model/model.pth`.

Training runs indefinitely until you close the window or stop the process. Expect hundreds of games before scores improve noticeably.

### Play as a Human

```bash
python snake_game_human.py
```

Use arrow keys to control the snake.

---

## Project Structure

```
snake-ai-pytorch/
├── agent.py              # Training loop and Agent class
├── game.py               # AI Snake environment (rewards, loop logic)
├── model.py              # Linear_QNet and QTrainer
├── helper.py             # Score plotting utility
├── snake_game_human.py   # Human-playable version
├── model/
│   └── model.pth         # Best saved model weights
├── README.md             # This file
└── PROJECT_GUIDE.md      # In-depth beginner-friendly documentation
```

---

## State Representation (11 features)

The agent does not see the full grid. It receives a compact binary vector:

| Index | Feature |
|-------|---------|
| 0–2 | Danger straight / right / left (wall or body) |
| 3–6 | Current direction (left, right, up, down) |
| 7–10 | Food relative position (left, right, up, down of head) |

---

## Actions (3 relative moves)

Actions are **relative to current heading**, not absolute directions:

- `[1, 0, 0]` — go straight
- `[0, 1, 0]` — turn right (clockwise)
- `[0, 0, 1]` — turn left (counter-clockwise)

---

## Rewards

| Event | Reward |
|-------|--------|
| Eat food | `+10` |
| Die (wall or self) | `-10` |
| Each step | `-0.1` |
| Revisit same cell (since last food) | `-2` |
| Oscillation loop detected | `-3` |

---

## Hyperparameters

| Parameter | Value | Location |
|-----------|-------|----------|
| Learning rate | `0.001` | `agent.py` |
| Discount \(\gamma\) | `0.9` | `agent.py` |
| Replay memory size | `100,000` | `agent.py` |
| Batch size | `1,000` | `agent.py` |
| Network | 11 → 256 → 3 | `agent.py` / `model.py` |
| Epsilon | `80 - n_games` (capped by random check) | `agent.py` |

---

## Learning Curve

Scores are noisy at first. Typical progression:

1. Random collisions and short games
2. Occasional food, still many loops
3. Longer survival; loop penalties help break bad habits
4. Higher average score as Q-values converge

---

## Credits & References

- Tutorial inspiration: [Python Engineer — Teach AI To Play Snake](https://www.youtube.com/playlist?list=PLqnslRFeH2UrDh7vUmJ60YrmWd64mTTKV)
- Theoretical background: UC Berkeley **CS 188** — Artificial Intelligence (Reinforcement Learning)
- Libraries: PyTorch, Pygame, NumPy, Matplotlib

---

## Further Reading

For a **line-by-line, beginner-level explanation** of every file, function, and AI concept in this repo, see **[PROJECT_GUIDE.md](PROJECT_GUIDE.md)**.
