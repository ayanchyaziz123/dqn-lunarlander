# DQN LunarLander Agent

Deep Q-Network (Double DQN) trained on OpenAI Gymnasium's LunarLander-v2 using PyTorch. The agent learns to land a spacecraft between two flags using only raw state observations — no hand-crafted rules.

## Results
- **Solve threshold:** avg reward ≥ 200 over 100 consecutive episodes
- **Typical solve time:** ~300–500 episodes (~30–60 min on CPU)
- **Architecture:** MLP 8 → 256 → 256 → 4 with Double DQN + Huber loss

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **macOS note:** LunarLander needs Box2D. If install fails:
> ```bash
> brew install swig
> pip install gymnasium[box2d]
> ```

## Usage

**Step 1 — Train the agent:**
Open `dqn_agent.ipynb` in Jupyter and run all cells. Training saves `model.pth` and `training_log.json`.

**Step 2 — Start the API:**
```bash
uvicorn main:app --reload
```

**Step 3 — Open the interface:**
Visit `http://localhost:8000` — click **Play Episode** to watch the trained agent land the spacecraft.

## Tech Stack
| Layer | Technology |
|---|---|
| RL Algorithm | Double DQN |
| Deep Learning | PyTorch |
| Environment | Gymnasium (LunarLander-v2) |
| API | FastAPI + Uvicorn |
| Frontend | Vanilla JS + Chart.js |
