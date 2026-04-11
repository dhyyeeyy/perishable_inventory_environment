# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import PerishableAction, PerishableObservation


class TestEnv(
    EnvClient[PerishableAction, PerishableObservation, State]
):
    """
    Client for the Test Env Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with TestEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(TestAction(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = TestEnv.from_docker_image("test_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(TestAction(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: PerishableAction) -> Dict:
        """
        Convert PerishableAction to JSON payload for step message.

        Args:
            action: PerishableAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "order_quantities": action.order_quantities,
        }

    def _parse_result(self, payload: Dict) -> StepResult[PerishableObservation]:
        """
        Parse server response into StepResult[PerishableObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with PerishableObservation
        """
        obs_data = payload.get("observation", {})
        observation = PerishableObservation(
            current_stock=obs_data.get("current_stock", {}),
            avg_age=obs_data.get("avg_age", {}),
            days_until_expiry=obs_data.get("days_until_expiry", {}),
            pending_deliveries=obs_data.get("pending_deliveries", {}),
            demand_today=obs_data.get("demand_today", {}),
            demand_forecast=obs_data.get("demand_forecast", {}),
            expired_today=obs_data.get("expired_today", {}),
            current_day=obs_data.get("current_day", 0),
            episode_days=obs_data.get("episode_days", 0),
            days_remaining=obs_data.get("days_remaining", 0),
            done=obs_data.get("done", False),
            step_reward=obs_data.get("step_reward", 0.0),
            cumulative_reward=obs_data.get("cumulative_reward", 0.0),
            step_metrics=obs_data.get("step_metrics", {}),
            ordering_cost=obs_data.get("ordering_cost", 0.0),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
