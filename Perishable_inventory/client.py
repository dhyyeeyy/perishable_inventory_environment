# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
TestEnv — HTTP client for the Perishable Inventory FastAPI server.

Replaces the openenv WebSocket-based EnvClient with direct HTTP calls to
match the app.py server which exposes:
    POST /reset   → {"observation": {...}}
    POST /step    → {"observation": {...}}
    GET  /state   → full state dict
    GET  /health  → liveness

The openenv EnvClient always opens a WebSocket at /ws, which app.py does
not provide — causing HTTP 403.  This client talks plain HTTP instead.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx

try:
    from Perishable_inventory.models import PerishableAction, PerishableObservation
except ImportError:
    from models import PerishableAction, PerishableObservation


# ---------------------------------------------------------------------------
# Lightweight StepResult (mirrors openenv.core.client_types.StepResult)
# ---------------------------------------------------------------------------

class StepResult:
    def __init__(
        self,
        observation: PerishableObservation,
        reward: float,
        done: bool,
    ):
        self.observation = observation
        self.reward      = reward
        self.done        = done


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

class TestEnv:
    """
    Async HTTP client for app.py.

    Usage (direct — server already running):
        env = TestEnv("http://localhost:8000")
        result = await env.reset(task_name="medium_task")
        result = await env.step(action)
        await env.close()

    Usage (Docker — start container then connect):
        env = await TestEnv.from_docker_image("perishable-inventory-env:latest")
        result = await env.reset(task_name="medium_task")
        ...
        await env.close()
    """

    # Port the Docker container exposes
    CONTAINER_PORT = 8000
    # How long to wait for the server to become ready after container start
    READY_TIMEOUT  = 60   # seconds
    READY_INTERVAL = 1.0  # poll interval

    def __init__(self, base_url: str = "http://localhost:8000"):
        self._base_url  = base_url.rstrip("/")
        self._client    = httpx.AsyncClient(base_url=self._base_url, timeout=30.0)
        self._container = None   # docker container handle, if any

    # ------------------------------------------------------------------
    # Docker helper
    # ------------------------------------------------------------------

    @classmethod
    async def from_docker_image(cls, image_name: str, port: int = 8000) -> "TestEnv":
        """
        Start a Docker container from *image_name* and wait for the server
        inside it to become ready, then return a connected TestEnv.

        Requires the 'docker' Python SDK:  pip install docker
        """
        import docker  # type: ignore

        dc        = docker.from_env()
        container = dc.containers.run(
            image_name,
            detach=True,
            ports={f"{cls.CONTAINER_PORT}/tcp": port},
            remove=True,
        )

        base_url = f"http://localhost:{port}"
        env      = cls(base_url)
        env._container = container

        # Poll /health until the server is up
        deadline = asyncio.get_event_loop().time() + cls.READY_TIMEOUT
        while asyncio.get_event_loop().time() < deadline:
            try:
                resp = await env._client.get("/health")
                if resp.status_code == 200:
                    print(f"[DEBUG] Container ready at {base_url}", flush=True)
                    return env
            except Exception:
                pass
            await asyncio.sleep(cls.READY_INTERVAL)

        await env.close()
        raise TimeoutError(
            f"Server in container {container.id[:12]} did not become ready "
            f"within {cls.READY_TIMEOUT}s"
        )

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def _parse_obs(self, obs_data: Dict) -> PerishableObservation:
        return PerishableObservation(
            current_stock     = obs_data.get("current_stock", {}),
            avg_age           = obs_data.get("avg_age", {}),
            days_until_expiry = obs_data.get("days_until_expiry", {}),
            pending_deliveries= obs_data.get("pending_deliveries", {}),
            demand_today      = obs_data.get("demand_today", {}),
            demand_forecast   = obs_data.get("demand_forecast", {}),
            expired_today     = obs_data.get("expired_today", {}),
            current_day       = obs_data.get("current_day", 0),
            episode_days      = obs_data.get("episode_days", 0),
            days_remaining    = obs_data.get("days_remaining", 0),
            done              = obs_data.get("done", False),
            step_reward       = obs_data.get("step_reward", 0.0),
            cumulative_reward = obs_data.get("cumulative_reward", 0.0),
            step_metrics      = obs_data.get("step_metrics", {}),
            ordering_cost     = obs_data.get("ordering_cost", 0.0),
        )

    async def reset(self, task_name: Optional[str] = None, seed: Optional[int] = None) -> StepResult:
        """POST /reset — start a new episode."""
        body: Dict[str, Any] = {}
        if task_name is not None:
            body["task_name"] = task_name
        if seed is not None:
            body["seed"] = seed

        resp = await self._client.post("/reset", json=body)
        resp.raise_for_status()
        data    = resp.json()
        obs_data = data.get("observation", data)   # tolerate flat response
        obs     = self._parse_obs(obs_data)
        # After reset, reward=0 and done=False
        return StepResult(observation=obs, reward=0.0, done=obs.done)

    async def step(self, action: PerishableAction) -> StepResult:
        """POST /step — advance the environment by one day."""
        payload = {"action": {"order_quantities": action.order_quantities}}
        resp    = await self._client.post("/step", json=payload)
        resp.raise_for_status()
        data     = resp.json()
        obs_data = data.get("observation", data)
        obs      = self._parse_obs(obs_data)

        # app.py only returns {"observation": ...} — reward lives in obs.step_reward
        reward = obs.step_reward
        done   = obs.done

        return StepResult(observation=obs, reward=reward, done=done)

    async def state(self) -> Dict:
        """GET /state — full environment state dict (used by grader)."""
        resp = await self._client.get("/state")
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        """Close the HTTP client and stop the Docker container if one was started."""
        try:
            await self._client.aclose()
        except Exception:
            pass

        if self._container is not None:
            try:
                self._container.stop(timeout=5)
            except Exception as e:
                print(f"[DEBUG] Container stop error: {e}", flush=True)
            self._container = None

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "TestEnv":
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()