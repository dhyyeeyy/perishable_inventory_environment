"""
app.py — Minimal FastAPI server for Perishable Inventory Environment
====================================================================
Bypasses create_app() which resets state between requests.
Maintains a single environment instance as module-level singleton.

Endpoints:
    GET  /health  — liveness check
    POST /reset   — reset episode (accepts optional task_name, seed)
    POST /step    — take one action
    GET  /state   — full environment state
    GET  /schema  — action/observation JSON schemas

Usage:
    uvicorn server.app:app --host 0.0.0.0 --port 8000
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload  (dev)
"""

from __future__ import annotations

import os
import sys
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Import path setup ────────────────────────────────────────────────────────
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)

from models import PerishableAction, PerishableObservation
from server.test_env_environment import PerishableInventoryEnvironment

# ── Singleton environment instance ───────────────────────────────────────────
# Created once at import time — persists across all requests
_env = None

def get_env():
    global _env
    if _env is None:
        _env = PerishableInventoryEnvironment(task_name="easy_task", seed=None)
    return _env

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Perishable Inventory Environment",
    description="OpenEnv-compatible RL environment for perishable goods inventory management",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response models ───────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_name: str | None = None
    seed: int | None = None


class StepRequest(BaseModel):
    action: PerishableAction


class HealthResponse(BaseModel):
    status: str
    task_name: str
    current_day: int
    episode_days: int
    done: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness check — always returns 200 if server is up."""
    return HealthResponse(
        status="healthy",
        task_name=get_env().task_name,
        current_day=get_env()._current_day,
        episode_days=get_env().episode_days,
        done=get_env()._done,
    )


@app.post("/reset")
def reset(request: ResetRequest = ResetRequest()):
    """
    Reset the environment for a new episode.

    Body (all optional):
        task_name: "easy_task" | "medium_task" | "hard_task"
        seed: integer for reproducibility
    """
    try:
        obs: PerishableObservation = get_env().reset(
            task_name=request.task_name,
            seed=request.seed,
        )
        return {"observation": obs.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
def step(request: StepRequest):
    """
    Take one step in the environment.

    Body:
        action: { "order_quantities": { "product_name": quantity, ... } }
    """
    try:
        obs: PerishableObservation = get_env().step(request.action)
        return {"observation": obs.model_dump()}
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state")
def state():
    """
    Get the full current environment state.
    Includes inventory, pending deliveries, cumulative metrics, performance.
    """
    try:
        return get_env().state
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/schema")
def schema():
    """Return JSON schemas for action and observation types."""
    return {
        "action": PerishableAction.model_json_schema(),
        "observation": PerishableObservation.model_json_schema(),
    }

@app.get("/web")
async def web_ui():
    return {"status": "ok", "message": "Perishable Inventory Environment", "docs": "/docs"}

@app.get("/")
async def root():
    return {
        "status": "ok",
        "environment": "Perishable Inventory Management",
        "endpoints": ["/reset", "/step", "/state", "/health", "/docs"]
    }

# ── Entry point ───────────────────────────────────────────────────────────────

def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run("server.app:app", host=host, port=port, reload=False)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    main(host=args.host, port=args.port)
else:
    main()