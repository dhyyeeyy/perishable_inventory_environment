# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Perishable Inventory Environment.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class PerishableAction(Action):
    """Action for Perishable Inventory Environment - order quantities per product."""

    order_quantities: dict[str, int] = Field(
        default_factory=dict,
        description="Order quantities per product (product_name -> units)"
    )


class PerishableObservation(Observation):
    """Observation from Perishable Inventory Environment."""

    current_stock: dict[str, float] = Field(default_factory=dict)
    avg_age: dict[str, float] = Field(default_factory=dict)
    days_until_expiry: dict[str, int] = Field(default_factory=dict)
    pending_deliveries: dict = Field(default_factory=dict)
    demand_today: dict[str, float] = Field(default_factory=dict)
    demand_forecast: dict[str, list[float]] = Field(default_factory=dict)
    expired_today: dict[str, float] = Field(default_factory=dict)
    current_day: int = 0
    episode_days: int = 0
    days_remaining: int = 0
    done: bool = False
    step_reward: float = 0.0
    cumulative_reward: float = 0.0
    step_metrics: dict = Field(default_factory=dict)
    ordering_cost: float = 0.0

