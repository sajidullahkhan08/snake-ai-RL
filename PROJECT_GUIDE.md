# Snake AI — Complete Project Guide

> **Audience:** Beginners in Python, Pygame, and Reinforcement Learning (especially students who studied CS 188–style material at Berkeley or similar courses).
>
> **Goal of this document:** Explain *everything* in this repository — what the project is, which AI ideas it uses, how those ideas appear in code, and what every important file and function does.

---

## Table of Contents

1. [Big Picture — What Is This Project?](#1-big-picture--what-is-this-project)
2. [Reinforcement Learning Concepts (CS 188 Style)](#2-reinforcement-learning-concepts-cs-188-style)
3. [How This Project Maps to an MDP](#3-how-this-project-maps-to-an-mdp)
4. [Architecture Overview](#4-architecture-overview)
5. [Training Loop — Step by Step](#5-training-loop--step-by-step)
6. [File-by-File Walkthrough](#6-file-by-file-walkthrough)
7. [Function-by-Function Reference](#7-function-by-function-reference)
8. [Loop Prevention — Why and How](#8-loop-prevention--why-and-how)
9. [Math Behind Q-Learning (Intuitive)](#9-math-behind-q-learning-intuitive)
10. [Hyperparameters Explained](#10-hyperparameters-explained)
11. [Common Questions](#11-common-questions)
12. [How to Experiment Further](#12-how-to-experiment-further)

---

## 1. Big Picture — What Is This Project?

Imagine you want a computer program to **learn** how to play Snake — not by you writing rules like "if food is above, go up," but by **trial and error**, getting better over thousands of games.

That is **Reinforcement Learning (RL)**.

This project contains:

1. A **game** (the environment) — Snake on a grid, built with Pygame.
2. An **agent** (the learner) — decides which way to turn each step.
3. A **neural network** (the brain) — estimates how good each move is in each situation.
4. A **training process** — plays game after game, remembers mistakes and successes, and updates the network.

When you run `python agent.py`, the snake starts playing terribly (mostly random moves). Over time it learns to survive longer and eat more food. The best model is saved to `model/model.pth`.

There is also `snake_game_human.py` — the same style of Snake, but **you** control it with the keyboard. That file is for fun and comparison; the AI training does not use it.

---

## 2. Reinforcement Learning Concepts (CS 188 Style)

If you took a course like **Berkeley CS 188**, you likely saw these ideas. This project uses several of them directly.

### 2.1 Agent and Environment

- **Environment:** The Snake game world (grid, snake body, food, walls).
- **Agent:** The code that picks actions based on what it "sees."

The environment does not know about AI. It only applies rules: move snake, check collision, give reward. The agent learns from rewards.

### 2.2 Markov Decision Process (MDP)

An MDP is the formal model of RL:

| MDP piece | In this project |
|-----------|-----------------|
| **States** \(S\) | 11 binary features (danger, direction, food location) |
| **Actions** \(A\) | 3 relative turns: straight, right, left |
| **Transitions** | Game physics in `game.py` — deterministic given action |
| **Rewards** \(R\) | +10 food, -10 death, -0.1 per step, loop penalties |
| **Discount** \(\gamma\) | `0.9` — future reward matters but less than immediate |

The **Markov property** (roughly): the 11 features are chosen so the agent has enough information to decide without needing the entire game history. (In practice, loop detection uses extra game-internal memory, but the *agent* still only sees 11 numbers.)

### 2.3 Policy

A **policy** \(\pi\) maps states to actions. Here:

- Early on: **epsilon-greedy** — mostly random exploration.
- Later: **greedy** — pick the action with highest predicted Q-value from the network.

### 2.4 Value Functions and Q-Learning

- **Q-value** \(Q(s, a)\): "How good is it to take action \(a\) in state \(s\)?"
- **Q-Learning** updates estimates toward the **Bellman equation**:

\[
Q(s,a) \leftarrow r + \gamma \max_{a'} Q(s', a')
\]

The neural network **approximates** \(Q\) because there are too many possible situations to store in a table.

### 2.5 Deep Q-Network (DQN)

Instead of a Q-table, we use a small neural network:

```
Input (11 numbers) → Hidden layer (256 neurons, ReLU) → Output (3 Q-values)
```

The action with the **largest** output is the "best" move (when not exploring randomly).

### 2.6 Experience Replay

After each step, the agent stores `(state, action, reward, next_state, done)` in a **replay buffer** (max 100,000 transitions).

When training on a full game, it samples a **random mini-batch** of 1,000 past experiences. This:

- Breaks correlation between consecutive frames.
- Reuses old data efficiently.
- Stabilizes learning.

This is classic **off-policy** learning with replay, as taught in DQN-style lectures.

### 2.7 Exploration vs. Exploitation

- **Exploration:** Try random moves to discover better strategies.
- **Exploitation:** Use what the network already learned.

`epsilon = 80 - n_games` (with random threshold) means early games explore more; later games trust the network more.

### 2.8 Reward Shaping

Raw rewards might be: +10 for food, -10 for death, 0 otherwise. The agent could survive a long time doing nothing useful.

We add **shaped** rewards:

- Small negative reward each step → encourages efficiency.
- Penalties for revisiting cells and oscillating → reduces self-collision loops.

Shaping guides learning but must be designed carefully so the agent still optimizes the real goal (score).

---

## 3. How This Project Maps to an MDP

```
┌─────────────────────────────────────────────────────────────┐
│                      TRAINING LOOP                          │
│                                                             │
│   ┌──────────┐    state (11)     ┌──────────┐              │
│   │  Agent   │ ───────────────►  │  Neural  │              │
│   │          │ ◄───────────────  │   Net    │              │
│   └────┬─────┘    Q-values (3)   └──────────┘              │
│        │ action [1,0,0] etc.                                │
│        ▼                                                    │
│   ┌──────────┐    reward, done   ┌──────────┐              │
│   │  Snake   │ ───────────────►  │  Replay  │              │
│   │  Game    │    next state     │  Memory  │              │
│   └──────────┘                   └──────────┘              │
└─────────────────────────────────────────────────────────────┘
```

**One timestep:**

1. Agent reads `state_old` from game.
2. Agent picks `action` (random or neural net).
3. Game executes action → `reward`, `done`, `score`, new positions.
4. Agent reads `state_new`.
5. Train on this single transition (short memory).
6. Store transition in replay buffer.
7. If `done`, reset game, train on batch (long memory), save best model.

---

## 4. Architecture Overview

```
snake-ai-pytorch/
│
├── game.py              ← Environment (MDP dynamics + rewards)
├── agent.py             ← Agent + training loop
├── model.py             ← Q-network + gradient update
├── helper.py            ← Plot scores during training
├── snake_game_human.py  ← Human version (no AI)
└── model/model.pth      ← Saved weights
```

**Dependency flow:**

```
agent.py  →  game.py, model.py, helper.py
model.py  →  PyTorch only
helper.py →  matplotlib
snake_game_human.py → standalone Pygame game
```

---

## 5. Training Loop — Step by Step

Open `agent.py` and find `train()`. Here is what happens **every frame**:

### Phase A — Before move

```python
state_old = agent.get_state(game)
final_move = agent.get_action(state_old)
```

- `get_state` converts the live game into 11 binary features.
- `get_action` returns `[1,0,0]` or `[0,1,0]` or `[0,0,1]`.

### Phase B — Environment step

```python
reward, done, score = game.play_step(final_move)
state_new = agent.get_state(game)
```

- Snake moves, rewards computed, maybe game ends.

### Phase C — Learn from this step

```python
agent.train_short_memory(state_old, final_move, reward, state_new, done)
agent.remember(state_old, final_move, reward, state_new, done)
```

- One gradient step on this transition.
- Append to replay deque.

### Phase D — End of game

```python
if done:
    game.reset()
    agent.n_games += 1
    agent.train_long_memory()
    # save model if record score, plot chart
```

- Batch training from replay memory.
- Persist best weights.

This repeats **forever** until you stop the program.

---

## 6. File-by-File Walkthrough

### 6.1 `game.py` — AI Environment

**Purpose:** Defines `SnakeGameAI`, the world the agent interacts with.

**Key ideas:**

- Grid-based movement in blocks of `BLOCK_SIZE = 20` pixels.
- Window default `640×480`.
- Snake is a list of `Point(x, y)` from head to tail.
- Direction is an `Enum`: RIGHT, LEFT, UP, DOWN.
- `play_step(action)` is the main RL interface: input action, output `(reward, game_over, score)`.

**Why relative actions?** The agent always thinks in terms of "straight / right / left" relative to current heading. That reduces symmetry — "go right" means the same maneuver whether the snake faces up or down.

**Loop prevention** lives here (see [Section 8](#8-loop-prevention--why-and-how)).

---

### 6.2 `agent.py` — The Learner

**Purpose:** `Agent` class + `train()` entry point.

**Responsibilities:**

| Responsibility | Method |
|----------------|--------|
| Build state vector | `get_state` |
| Choose action | `get_action` |
| Store experience | `remember` |
| Batch training | `train_long_memory` |
| Online training | `train_short_memory` |

**Constants:**

- `MAX_MEMORY = 100_000` — replay buffer capacity.
- `BATCH_SIZE = 1000` — mini-batch size for long memory training.
- `LR = 0.001` — Adam learning rate.

---

### 6.3 `model.py` — Neural Network and Trainer

**Purpose:** Two classes:

1. **`Linear_QNet`** — PyTorch module, 2 linear layers.
2. **`QTrainer`** — applies Bellman target and backprop.

**`Linear_QNet`:**

- `forward(x)` — compute Q-values for each action.
- `save()` — write `state_dict` to `./model/model.pth`.

**`QTrainer.train_step`:**

- Computes predicted Q from current state.
- Builds target: for the action taken, set target to \(r + \gamma \max Q(s')\) (or just \(r\) if done).
- MSE loss between prediction and target.
- `optimizer.step()`.

---

### 6.4 `helper.py` — Visualization

**Purpose:** `plot(scores, mean_scores)` draws two curves:

- Per-game score.
- Running mean score.

Uses `matplotlib` with interactive mode (`plt.ion()`) and `IPython.display` for clearing output. Useful when running in notebooks; still works in many terminal setups.

---

### 6.5 `snake_game_human.py` — Human Play

**Purpose:** Classic Snake for a human player.

**Differences from `game.py`:**

| Feature | `game.py` (AI) | `snake_game_human.py` |
|---------|----------------|------------------------|
| Class name | `SnakeGameAI` | `SnakeGame` |
| Control | AI action vector | Arrow keys |
| Returns | reward, done, score | done, score |
| Speed | 40 FPS | 20 FPS |
| RL rewards | Yes | No |

Same drawing style, same collision rules (without loop penalties).

---

## 7. Function-by-Function Reference

### 7.1 `game.py`

#### `class Direction(Enum)`

Named constants for facing. Using `Enum` avoids magic numbers and bugs.

#### `Point = namedtuple('Point', 'x, y')`

Lightweight immutable coordinate. `Point(100, 200)` — access `.x`, `.y`.

#### `SnakeGameAI.__init__(w=640, h=480)`

- Creates Pygame window and clock.
- Calls `reset()` for initial state.

#### `SnakeGameAI.reset()`

Starts a new episode:

- Direction RIGHT.
- Head at center; snake length 3 (horizontal).
- Score 0.
- Random food placement.
- `frame_iteration = 0`.
- Clears `position_history` and `recent_head_moves` (loop tracking).

#### `SnakeGameAI._place_food()`

- Picks random grid-aligned `(x, y)`.
- If food spawns on snake body, recurse until free cell found.

#### `SnakeGameAI.play_step(action)` — **Most important**

**Parameters:** `action` — numpy-like `[1,0,0]`, `[0,1,0]`, or `[0,0,1]`.

**Returns:** `(reward, game_over, score)`.

**Steps:**

1. Increment `frame_iteration`.
2. Handle Pygame quit events.
3. `_move(action)` — update head position and direction.
4. Insert new head at front of `snake` list.
5. Start `reward = -0.1` (step penalty).
6. If head in `position_history` → `reward -= 2`.
7. Track head in `recent_head_moves`; if only 1–2 unique cells in last 8 moves → `reward -= 3`.
8. Add head to `position_history`.
9. If collision or too many frames → `game_over`, `reward = -10`, return early.
10. If head on food → score++, `reward = 10`, new food, clear loop trackers.
11. Else pop tail (snake didn't grow).
12. Redraw UI, tick clock.
13. Return tuple.

#### `SnakeGameAI.is_collision(pt=None)`

Checks if point `pt` (default: head):

- Is outside `[0, w)` / `[0, h)` bounds (with block size margin), or
- Is in `snake[1:]` (body segments, not head).

Also used by `get_state` to probe **hypothetical** adjacent cells for danger flags.

#### `SnakeGameAI._update_ui()`

Clears screen, draws snake segments (blue), food (red), score text, flips display.

#### `SnakeGameAI._move(action)`

Converts relative action to absolute direction using clockwise order `[RIGHT, DOWN, LEFT, UP]`:

- Straight → same index.
- Right → `(idx + 1) % 4`.
- Left → `(idx - 1) % 4`.

Updates `head` coordinates by ±`BLOCK_SIZE`.

---

### 7.2 `agent.py`

#### `Agent.__init__()`

Initializes counters, `gamma`, replay `deque`, `Linear_QNet(11, 256, 3)`, and `QTrainer`.

#### `Agent.get_state(game)`

Builds the **11-dimensional** state:

**Danger (3 bits)** — would we collide if we went straight / right / left relative to current direction?

Example for "danger straight": if facing right, check collision at `point_r`.

**Direction (4 bits)** — one-hot style: which of L/R/U/D is current direction.

**Food (4 bits)** — booleans: is food left, right, up, or down of head?

Returns `np.array` of ints (0 or 1).

#### `Agent.remember(...)`

Appends tuple to deque. When full, oldest auto-dropped (`maxlen`).

#### `Agent.train_long_memory()`

If memory > batch size, `random.sample` 1000 transitions; else use all. Passes batch to `trainer.train_step`.

#### `Agent.train_short_memory(...)`

Single transition training — called every frame.

#### `Agent.get_action(state)`

1. Set `epsilon = 80 - n_games` (can go negative → pure exploitation).
2. If `random.randint(0, 200) < epsilon` → random action index 0–2.
3. Else → run network, `argmax` of 3 outputs.
4. Convert to one-hot `[0,0,1]` style list.

#### `train()`

Main infinite loop (see [Section 5](#5-training-loop--step-by-step)). Creates `Agent` and `SnakeGameAI`, tracks record score, calls `plot`, saves model on new record.

---

### 7.3 `model.py`

#### `Linear_QNet.__init__(input_size, hidden_size, output_size)`

Registers `linear1` and `linear2` layers.

#### `Linear_QNet.forward(x)`

`ReLU(W1 x + b1)` then `W2 h + b2` → 3 Q-values.

#### `Linear_QNet.save(file_name='model.pth')`

Creates `./model/` if needed, saves weights.

#### `QTrainer.__init__(model, lr, gamma)`

Adam optimizer + MSE loss.

#### `QTrainer.train_step(state, action, reward, next_state, done)`

Handles both single example and batch (shape checks).

For each index `idx`:

- `pred = model(state)` — all 3 Q-values.
- `target = pred.clone()` — start from current predictions.
- Compute `Q_new`:
  - If episode done: `Q_new = reward`.
  - Else: `Q_new = reward + gamma * max(model(next_state))`.
- `target[idx][action_index] = Q_new` — only update Q for action actually taken.

Loss = MSE(pred, target). Backprop, optimizer step.

**Note:** This is **vanilla** DQN (not Double DQN, not Dueling, no target network). Simpler for teaching.

---

### 7.4 `helper.py`

#### `plot(scores, mean_scores)`

Clears figure, plots both lists, labels axes, annotates latest values, short pause for animation effect.

---

### 7.5 `snake_game_human.py`

#### `SnakeGame` class

Similar structure to AI game but:

- `play_step()` reads keyboard only.
- `_move(direction)` takes absolute direction.
- `_is_collision()` — same wall/body logic.
- `__main__` runs until game over, prints final score.

---

## 8. Loop Prevention — Why and How

### The Problem

Untrained or partially trained agents often:

1. Survive without dying immediately.
2. Circle in a small area.
3. Eventually bite their tail → game over.

Without guidance, **surviving** with 0 reward each step is acceptable until a random collision ends the game.

### The Solution (in `game.py`)

| Mechanism | Effect |
|-----------|--------|
| **Step penalty (-0.1)** | Longer paths are worse even if alive |
| **Revisit penalty (-2)** | Returning to a cell since last food is discouraged |
| **Oscillation penalty (-3)** | Back-and-forth between 1–2 cells flagged |
| **Episode cap (50 × length)** | Forces reset on unproductive long games |
| **Clear history on food** | Legitimate new paths after eating aren't punished |

### How `position_history` works

- After each move, current head cell is added to a `set`.
- If head is **already** in the set (before adding), subtract 2 from reward.
- When food eaten, `clear()` the set — new "segment" of pathfinding.

### How `recent_head_moves` works

- `deque` with `maxlen=8` stores last 8 head positions.
- When full, if `len(unique positions) <= 2`, the snake is ping-ponging → subtract 3.

Together, the Q-network learns that loops lead to negative cumulative reward, so greedy policy prefers food-directed paths.

---

## 9. Math Behind Q-Learning (Intuitive)

### Bellman idea

"The value of taking action \(a\) in state \(s\) equals immediate reward plus discounted best future value."

In code (`model.py`):

```python
Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))
```

`torch.max` picks best action in **next** state according to **current** network (standard DQN).

### Why only update one action's Q?

We took **one** action. We only know the return for **that** action. Other actions' targets stay at their current predictions (cloned from `pred`).

### MSE loss

Penalizes gap between network output and Bellman target. Over many steps, Q-values drift toward consistent predictions.

---

## 10. Hyperparameters Explained

| Name | Value | What if you change it? |
|------|-------|------------------------|
| `LR` 0.001 | Learning speed | Too high → unstable; too low → slow learning |
| `gamma` 0.9 | Future reward weight | Closer to 1 → more long-term planning |
| `BATCH_SIZE` 1000 | Replay sample size | Larger → smoother gradients, more compute |
| `MAX_MEMORY` 100k | Buffer size | More diverse old experiences |
| Hidden 256 | Network capacity | Bigger may overfit less on complex tasks |
| Epsilon schedule | 80 - games | More exploration early if you increase 80 |
| Step penalty -0.1 | Path cost | Stronger → more aggressive food seeking |
| Loop penalties | -2, -3 | Stronger → faster loop breaking, may hurt exploration |

---

## 11. Common Questions

### Why 11 state features and not the full board?

Full grid state is huge (640×480 grid). Compact features train faster and match classic tutorial design. Trade-off: agent may miss some global patterns.

### Why 3 actions instead of 4 directions?

Relative turns reduce duplicate learning ("straight" always means continue current heading).

### Does the human game help training?

No. Only `agent.py` + `game.py` train the model. Human version is separate.

### Where is the model loaded for inference?

This repo trains and saves on record. To **play** with a saved model you'd add a script that loads `torch.load` / `load_state_dict` and runs `get_action` without training — not included by default.

### Why matplotlib + IPython in helper?

From notebook-oriented tutorials. If plotting fails in plain terminal, training still works; only the chart may not show.

### Font error on Linux?

Replace `pygame.font.Font('arial.ttf', 25)` with `pygame.font.SysFont('arial', 25)` in `game.py` and `snake_game_human.py`.

---

## 12. How to Experiment Further

Ideas aligned with CS 188 / RL courses:

1. **Target network** — separate slow-updating net for stable targets (classic DQN improvement).
2. **Double DQN** — reduce overestimation of Q-values.
3. **Richer state** — distance to food, grid channels, or CNN on pixel frame.
4. **Different reward** — only +1/-1, or reward for distance decrease to food.
5. **Load and evaluate** — script that runs trained model without exploration.
6. **Compare human vs AI** — same grid size, compare high scores.

---

## Quick Reference Card

```
Run training:     python agent.py
Play human:       python snake_game_human.py
Best model:       model/model.pth

State size:       11
Actions:          3 (straight, right, left)
Network:          11 → 256 → 3
Algorithm:        Deep Q-Learning + experience replay + epsilon-greedy

Rewards:
  Food:           +10
  Death:          -10
  Step:           -0.1
  Revisit loop:   -2
  Oscillation:    -3
```

---

## Glossary

| Term | Meaning |
|------|---------|
| **Episode** | One game from reset to death |
| **Step** | One snake move |
| **Done** | Episode ended (terminal state) |
| **Replay buffer** | Storage of past transitions |
| **Policy** | Rule for choosing actions |
| **Exploration** | Random tries |
| **Exploitation** | Use learned Q-values |
| **Shaping** | Extra rewards to guide learning |
| **Off-policy** | Learn from data generated by older policies |

---

*This guide documents the snake-ai-pytorch project as used for Artificial Intelligence coursework with Reinforcement Learning fundamentals from the CS 188 tradition.*
