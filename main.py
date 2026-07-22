from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import cv2
import base64
import json
from pathlib import Path

DEVICE = torch.device("cpu")


class DQN(nn.Module):
    def __init__(self, state_dim=8, action_dim=4, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


model = None
training_log = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, training_log

    model_path = Path("model.pth")
    if model_path.exists():
        model = DQN().to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        print("Model loaded.")
    else:
        print("model.pth not found — run the notebook first.")

    log_path = Path("training_log.json")
    if log_path.exists():
        with open(log_path) as f:
            training_log = json.load(f)
        print("Training log loaded.")

    yield


app = FastAPI(title="DQN LunarLander", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(open("index.html").read())


@app.get("/health")
async def health():
    return {
        "model_loaded": model is not None,
        "log_loaded": bool(training_log),
    }


@app.get("/metrics")
async def metrics():
    if not training_log:
        return JSONResponse({"error": "No training log. Run the notebook first."}, status_code=404)
    return training_log


@app.get("/play")
async def play(steps: int = 600):
    if model is None:
        return JSONResponse({"error": "Model not found. Run the notebook first."}, status_code=404)

    try:
        env = gym.make("LunarLander-v3", render_mode="rgb_array")
        state, _ = env.reset()

        frames = []
        total_reward = 0.0
        terminated = False
        done = False
        step = 0

        while not done and step < steps:
            frame = env.render()
            _, buf = cv2.imencode(
                ".jpg",
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 80],
            )
            frames.append(base64.b64encode(buf).decode())

            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                action = model(state_t).argmax().item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated) or bool(truncated)
            total_reward += float(reward)
            step += 1

        env.close()

        return {
            "frames": frames,
            "total_reward": round(total_reward, 2),
            "steps": int(step),
            "landed": bool(terminated) and total_reward > 0,
        }
    except Exception as e:
        import traceback
        return JSONResponse({"error": str(e), "detail": traceback.format_exc()}, status_code=500)
