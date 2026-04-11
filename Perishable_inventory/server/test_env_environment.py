"""
Perishable Inventory Management - RL Environment (Server Side)
==============================================================
Implements the OpenEnv Environment interface.

Key design decisions:
- Inventory is tracked as a list of batches per product: [(units, age_in_days), ...]
  This enables FIFO selling and accurate per-unit holding cost (age-weighted).
- Demand is generated for the FULL episode during reset() using the DemandGenerator,
  calibrated so initial inventory clears in (delivery_time + buffer) days.
- Orders placed on day T arrive on day T + delivery_time (sampled from config range).
- Supplier noise reduces actual delivered quantity (medium/hard only).
- Reward is computed per step using the formula agreed upon:
    reward = revenue
           - stockout_multiplier * (sell_price - buy_price) * lost_demand
           - sum(holding_cost_per_unit_day * buy_price * (1 - remaining_life/max_life) * units)
           - waste_multiplier * buy_price * expired_units
"""

from __future__ import annotations

import json
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import sys

import os
from openenv.core.env_server.interfaces import Environment

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Add it to sys.path
sys.path.append(parent_dir)
from models import PerishableAction, PerishableObservation
# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent / "grader" / "config_taks.json"


def load_task_config(task_name: str) -> dict:
    """Load task config from config_taks.json by task key (easy_task / medium_task / hard_task)."""
    with open(CONFIG_PATH) as f:
        all_tasks = json.load(f)
    if task_name not in all_tasks["tasks"]:
        raise ValueError(
            f"Unknown task '{task_name}'. "
            f"Available: {list(all_tasks['tasks'].keys())}"
        )
    return all_tasks["tasks"][task_name]


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    """A single received batch of one product."""
    units: float          # remaining units in this batch
    age: int              # days since this batch arrived (0 = arrived today)
    max_life: int         # shelf life of this product in days


@dataclass
class PendingDelivery:
    """An order that has been placed but not yet arrived."""
    product_name: str
    ordered_qty: float    # qty the agent ordered
    actual_qty: float     # qty after supplier noise
    arrive_on_day: int    # absolute day number when this delivery lands


# ---------------------------------------------------------------------------
# Demand Generator
# ---------------------------------------------------------------------------

class DemandGenerator:
    """
    Pre-generates the full episode demand for every product on every day.

    Calibration logic
    -----------------
    Target: initial_inventory should be cleared in `clearance_days` days.
        clearance_days = delivery_time_max + 3  (buffer so stock doesn't run out
                                                  before first replenishment arrives)

    calibration_factor = initial_inventory / (base_demand * clearance_days)

    If calibration_factor is between 0.5 and 2.0, base_demand is fine as-is.
    Otherwise, we scale base_demand to match the clearance target.
    The random noise, weekend, and festival multipliers are applied on top.
    """

    # How many extra days of buffer beyond max delivery time
    CLEARANCE_BUFFER = 3

    def __init__(
        self,
        products: list[dict],
        demand_cfg: dict,
        episode_days: int,
        delivery_days_max: int,
        rng: random.Random,
    ):
        self.products = {p["name"]: p for p in products}
        self.noise = demand_cfg["noise"]
        self.weekend_multiplier = demand_cfg["weekend_multiplier"]
        self.festival_multiplier = demand_cfg["festival_multiplier"]
        self.festival_days = set(demand_cfg["festival_days"])
        self.episode_days = episode_days
        self.delivery_days_max = delivery_days_max
        self.rng = rng

        # Compute calibrated base demands
        self._calibrated_demand: dict[str, float] = {}
        clearance_days = delivery_days_max + self.CLEARANCE_BUFFER
        for name, p in self.products.items():
            target_demand = p["initial_inventory"] / clearance_days
            cal_factor = target_demand / p["base_demand"]
            # Only adjust if significantly off; keeps realistic products realistic
            if 0.5 <= cal_factor <= 2.0:
                self._calibrated_demand[name] = p["base_demand"]
            else:
                # Scale towards target but dampen the correction to avoid extremes
                self._calibrated_demand[name] = (p["base_demand"] + target_demand) / 2

        # Pre-generate full episode demand matrix: demand[day][product_name] = float
        self._demand_schedule: list[dict[str, float]] = []
        self._generate_full_episode()

    def _day_multiplier(self, day: int) -> float:
        """Returns combined demand multiplier for a given day (1-indexed)."""
        multiplier = 1.0
        # Weekend: days 6 and 7 of each week (day % 7 in {5, 6} for 0-indexed)
        if (day - 1) % 7 in (5, 6):
            multiplier *= self.weekend_multiplier
        # Festival
        if day in self.festival_days:
            multiplier *= self.festival_multiplier
        return multiplier

    def _generate_full_episode(self):
        """Pre-generate demand for all days and all products."""
        self._demand_schedule = []
        for day in range(1, self.episode_days + 1):
            day_multiplier = self._day_multiplier(day)
            day_demand: dict[str, float] = {}
            for name, base in self._calibrated_demand.items():
                # Multiplicative noise: uniform in [1 - noise, 1 + noise]
                noise_factor = 1.0 + self.rng.uniform(-self.noise, self.noise)
                raw_demand = base * noise_factor * day_multiplier
                # Demand is always non-negative
                day_demand[name] = max(0.0, raw_demand)
            self._demand_schedule.append(day_demand)

    def get_demand(self, day: int) -> dict[str, float]:
        """
        Return pre-generated demand for a given day (1-indexed).
        Returns dict of {product_name: demand_units}.
        """
        if day < 1 or day > self.episode_days:
            raise IndexError(f"Day {day} out of episode range [1, {self.episode_days}]")
        return dict(self._demand_schedule[day - 1])

    def peek_demand(self, day: int, horizon: int = 3) -> dict[str, list[float]]:
        """
        Return a demand forecast for [day, day+horizon) — used in observation.
        The agent sees upcoming demand (simulates real-world demand forecasting).
        """
        forecast: dict[str, list[float]] = defaultdict(list)
        for d in range(day, min(day + horizon, self.episode_days + 1)):
            for name, val in self._demand_schedule[d - 1].items():
                forecast[name].append(round(val, 2))
        return dict(forecast)


# ---------------------------------------------------------------------------
# Main Environment
# ---------------------------------------------------------------------------

class PerishableInventoryEnvironment(Environment):
    """
    OpenEnv-compatible environment for perishable inventory management.

    State:
        - inventory: Dict[product_name, List[Batch]]  (FIFO batches)
        - pending_deliveries: List[PendingDelivery]
        - current_day: int
        - episode_id: str
        - cumulative_reward: float
        - metrics: waste, stockout, revenue totals

    Action (from agent):
        Dict[product_name, int]  →  order quantity for each product

    Observation (returned to agent):
        - current_stock per product (total units)
        - avg_age per product (weighted average days old)
        - days_until_expiry per product (min remaining life)
        - pending_deliveries per product (qty in transit)
        - demand_today per product (what actually happened)
        - demand_forecast per product (next 3 days)
        - current_day, episode_days, done
        - step_reward, cumulative_reward
        - step_metrics: {revenue, waste_cost, stockout_penalty, holding_cost}
    """

    def __init__(self, task_name: str = "easy_task", seed: int | None = None):
        self.task_name = task_name
        self.seed = seed

        # Load config
        task = load_task_config(task_name)
        self.cfg = task["config"]
        self.thresholds = task["thresholds"]
        self.difficulty = task.get("difficulty", task_name.split("_")[0])

        self.products: list[dict] = self.cfg["products"]
        self.product_names: list[str] = [p["name"] for p in self.products]
        self.product_map: dict[str, dict] = {p["name"]: p for p in self.products}

        self.episode_days: int = self.cfg["store"]["episode_days"]

        # Logistics config
        logistics = self.cfg["logistics"]
        self.delivery_days_range: tuple[int, int] = tuple(logistics["delivery_days"])
        supplier_noise_cfg = logistics["supplier_noise"]
        if isinstance(supplier_noise_cfg, (int, float)):
            self.supplier_noise_range: tuple[float, float] = (0.0, 0.0)
        else:
            self.supplier_noise_range = tuple(supplier_noise_cfg)

        # Reward weights
        rw = self.cfg["reward_weights"]
        self.holding_cost_per_unit_day: float = rw["holding_cost_per_unit_day"]
        self.waste_multiplier: float = rw["waste_multiplier"]
        self.stockout_multiplier: float = rw["stockout_multiplier"]

        # Runtime state (initialized in reset)
        self._rng: random.Random = random.Random(seed)
        self._inventory: dict[str, list[Batch]] = {}
        self._pending_deliveries: list[PendingDelivery] = []
        self._demand_gen: DemandGenerator | None = None
        self._current_day: int = 0
        self._episode_id: str = ""
        self._done: bool = False

        # Episode-level tracking
        self._cumulative_reward: float = 0.0
        self._total_revenue: float = 0.0
        self._total_waste_cost: float = 0.0
        self._total_stockout_penalty: float = 0.0
        self._total_holding_cost: float = 0.0
        self._total_units_demanded: dict[str, float] = {}
        self._total_units_sold: dict[str, float] = {}
        self._total_units_expired: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self, task_name: str | None = None, seed: int | None = None) -> dict:
        """
        Initialize a new episode.
        - Reinitializes inventory with initial_inventory units as fresh batches.
        - Creates DemandGenerator calibrated to initial inventory and delivery time.
        - Returns initial observation (day 0 → no demand has occurred yet).
        """
        if task_name is not None and task_name != self.task_name:
            self.task_name = task_name
            task = load_task_config(task_name)
            self.cfg = task["config"]
            self.thresholds = task["thresholds"]
            self.difficulty = task.get("difficulty", task_name.split("_")[0])
            self.products = self.cfg["products"]
            self.product_names = [p["name"] for p in self.products]
            self.product_map = {p["name"]: p for p in self.products}
            self.episode_days = self.cfg["store"]["episode_days"]
            logistics = self.cfg["logistics"]
            self.delivery_days_range = tuple(logistics["delivery_days"])
            supplier_noise_cfg = logistics["supplier_noise"]
            self.supplier_noise_range = (
                (0.0, 0.0) if isinstance(supplier_noise_cfg, (int, float))
                else tuple(supplier_noise_cfg)
            )
            rw = self.cfg["reward_weights"]
            self.holding_cost_per_unit_day = rw["holding_cost_per_unit_day"]
            self.waste_multiplier = rw["waste_multiplier"]
            self.stockout_multiplier = rw["stockout_multiplier"]

        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)

        self._episode_id = str(uuid.uuid4())
        self._current_day = 0
        self._done = False
        self._pending_deliveries = []

        # Reset episode metrics
        self._cumulative_reward = 0.0
        self._total_revenue = 0.0
        self._total_waste_cost = 0.0
        self._total_stockout_penalty = 0.0
        self._total_holding_cost = 0.0
        self._total_units_demanded = {n: 0.0 for n in self.product_names}
        self._total_units_sold = {n: 0.0 for n in self.product_names}
        self._total_units_expired = {n: 0.0 for n in self.product_names}

        # Initialize inventory: each product starts as one fresh batch
        self._inventory = {}
        for p in self.products:
            initial_batch = Batch(
                units=float(p["initial_inventory"]),
                age=0,
                max_life=p["shelf_life"],
            )
            self._inventory[p["name"]] = [initial_batch]

        # Build demand generator calibrated to initial inventory + delivery time
        delivery_max = self.delivery_days_range[1]
        self._demand_gen = DemandGenerator(
            products=self.products,
            demand_cfg=self.cfg["demand"],
            episode_days=self.episode_days,
            delivery_days_max=delivery_max,
            rng=self._rng,
        )

        return self._build_observation(
            step_reward=0.0,
            demand_today={n: 0.0 for n in self.product_names},
            step_metrics={
                "revenue": 0.0,
                "waste_cost": 0.0,
                "stockout_penalty": 0.0,
                "holding_cost": 0.0,
            },
        )

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action: dict[str, int]) -> dict:
        """
        Advance the environment by one day.

        Flow per step:
        1. Age existing inventory by 1 day; remove expired batches (collect expiry penalty).
        2. Deliver any pending orders that are due today.
        3. Satisfy today's demand using FIFO from inventory; track stockouts.
        4. Place new orders from agent action (add to delivery queue).
        5. Compute reward.
        6. Advance day counter; check if episode is done.
        7. Return observation.

        Args:
            action: Dict[product_name, int] — order quantities for each product.
                    Missing products default to 0 (no order).
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        self._current_day += 1
        day = self._current_day

        # ── 1. Age inventory and expire old batches ──────────────────────────
        expired_units: dict[str, float] = {n: 0.0 for n in self.product_names}
        for name in self.product_names:
            surviving_batches = []
            for batch in self._inventory[name]:
                batch.age += 1
                remaining_life = batch.max_life - batch.age
                if remaining_life <= 0:
                    # Batch has expired
                    expired_units[name] += batch.units
                    self._total_units_expired[name] += batch.units
                else:
                    surviving_batches.append(batch)
            self._inventory[name] = surviving_batches

        # ── 2. Deliver pending orders due today ──────────────────────────────
        still_pending = []
        for delivery in self._pending_deliveries:
            if delivery.arrive_on_day <= day:
                # Add as fresh batch (age 0) with product's shelf life
                p = self.product_map[delivery.product_name]
                new_batch = Batch(
                    units=delivery.actual_qty,
                    age=0,
                    max_life=p["shelf_life"],
                )
                self._inventory[delivery.product_name].append(new_batch)
            else:
                still_pending.append(delivery)
        self._pending_deliveries = still_pending

        # ── 3. Satisfy demand (FIFO selling) ─────────────────────────────────
        demand_today = self._demand_gen.get_demand(day)
        units_sold: dict[str, float] = {}
        lost_demand: dict[str, float] = {}

        for name in self.product_names:
            demand = demand_today[name]
            self._total_units_demanded[name] += demand
            remaining_demand = demand
            total_sold = 0.0

            # FIFO: sell from oldest batch first
            for batch in self._inventory[name]:
                if remaining_demand <= 0:
                    break
                sell = min(batch.units, remaining_demand)
                batch.units -= sell
                total_sold += sell
                remaining_demand -= sell

            # Remove exhausted batches
            self._inventory[name] = [
                b for b in self._inventory[name] if b.units > 0
            ]

            units_sold[name] = total_sold
            lost_demand[name] = max(0.0, remaining_demand)
            self._total_units_sold[name] += total_sold

        # ── 4. Place new orders from agent action ────────────────────────────
        for name in self.product_names:
            ordered_qty = float(action.get(name, 0))
            if ordered_qty <= 0:
                continue

            p = self.product_map[name]
            # Clamp to max_order
            ordered_qty = min(ordered_qty, float(p["max_order"]))

            # Apply supplier noise: actual delivery is (1 - noise) * ordered
            noise = self._rng.uniform(*self.supplier_noise_range)
            actual_qty = ordered_qty * (1.0 - noise)

            # Sample delivery time
            delivery_time = self._rng.randint(
                self.delivery_days_range[0],
                self.delivery_days_range[1],
            )
            arrive_on = day + delivery_time

            self._pending_deliveries.append(
                PendingDelivery(
                    product_name=name,
                    ordered_qty=ordered_qty,
                    actual_qty=actual_qty,
                    arrive_on_day=arrive_on,
                )
            )

        # ── 5. Compute reward ────────────────────────────────────────────────
        step_revenue = 0.0
        step_stockout_penalty = 0.0
        step_holding_cost = 0.0
        step_waste_cost = 0.0

        for name in self.product_names:
            p = self.product_map[name]
            sell_price = p["sell_price"]
            buy_price = p["buy_price"]
            max_life = p["shelf_life"]

            # Revenue from sales (net of procurement: we count revenue minus buy cost of sold units)
            step_revenue += (sell_price - buy_price) * units_sold[name]

            # Stockout penalty: lost margin × multiplier
            step_stockout_penalty += (
                self.stockout_multiplier
                * (sell_price - buy_price)
                * lost_demand[name]
            )

            # Holding cost: age-weighted, higher cost for older stock
            for batch in self._inventory[name]:
                remaining_life = batch.max_life - batch.age
                age_fraction = 1.0 - (remaining_life / max_life)
                # age_fraction: 0 (fresh) → 1 (about to expire)
                step_holding_cost += (
                    self.holding_cost_per_unit_day
                    * buy_price
                    * age_fraction
                    * batch.units
                )

            # Expiry penalty: full buy cost × waste multiplier
            step_waste_cost += (
                self.waste_multiplier
                * buy_price
                * expired_units[name]
            )

        step_reward = step_revenue - step_stockout_penalty - step_holding_cost - step_waste_cost

        # Update episode totals
        self._cumulative_reward += step_reward
        self._total_revenue += step_revenue
        self._total_stockout_penalty += step_stockout_penalty
        self._total_holding_cost += step_holding_cost
        self._total_waste_cost += step_waste_cost

        # ── 6. Check done ────────────────────────────────────────────────────
        self._done = day >= self.episode_days

        step_metrics = {
            "revenue": round(step_revenue, 4),
            "waste_cost": round(step_waste_cost, 4),
            "stockout_penalty": round(step_stockout_penalty, 4),
            "holding_cost": round(step_holding_cost, 4),
        }

        return self._build_observation(
            step_reward=step_reward,
            demand_today=demand_today,
            step_metrics=step_metrics,
            expired_units=expired_units,
        )

    # ------------------------------------------------------------------
    # State property
    # ------------------------------------------------------------------

    @property
    def state(self) -> dict:
        """
        Full serializable environment state.
        Used by OpenEnv's /state endpoint and for debugging/evaluation.
        """
        inventory_state: dict[str, Any] = {}
        for name in self.product_names:
            inventory_state[name] = [
                {
                    "units": round(b.units, 3),
                    "age": b.age,
                    "max_life": b.max_life,
                    "remaining_life": b.max_life - b.age,
                }
                for b in self._inventory.get(name, [])
            ]

        pending_state = [
            {
                "product": d.product_name,
                "ordered_qty": round(d.ordered_qty, 3),
                "actual_qty": round(d.actual_qty, 3),
                "arrive_on_day": d.arrive_on_day,
                "days_until_arrival": max(0, d.arrive_on_day - self._current_day),
            }
            for d in self._pending_deliveries
        ]

        # Service level per product
        service_levels: dict[str, float] = {}
        for name in self.product_names:
            demanded = self._total_units_demanded[name]
            sold = self._total_units_sold[name]
            service_levels[name] = round(sold / demanded, 4) if demanded > 0 else 1.0

        # Waste rate per product
        waste_rates: dict[str, float] = {}
        for name in self.product_names:
            total_received = (
                self.product_map[name]["initial_inventory"]
                + sum(
                    d.actual_qty
                    for d in self._pending_deliveries
                    if d.product_name == name
                )
                + self._total_units_sold[name]
                + self._total_units_expired[name]
            )
            expired = self._total_units_expired[name]
            waste_rates[name] = (
                round(expired / total_received, 4) if total_received > 0 else 0.0
            )

        return {
            "episode_id": self._episode_id,
            "task_name": self.task_name,
            "difficulty": self.difficulty,
            "current_day": self._current_day,
            "episode_days": self.episode_days,
            "done": self._done,
            "inventory": inventory_state,
            "pending_deliveries": pending_state,
            "cumulative_metrics": {
                "cumulative_reward": round(self._cumulative_reward, 4),
                "total_revenue": round(self._total_revenue, 4),
                "total_waste_cost": round(self._total_waste_cost, 4),
                "total_stockout_penalty": round(self._total_stockout_penalty, 4),
                "total_holding_cost": round(self._total_holding_cost, 4),
            },
            "performance": {
                "service_levels": service_levels,
                "waste_rates": waste_rates,
            },
            "thresholds": self.thresholds,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_observation(
        self,
        step_reward: float,
        demand_today: dict[str, float],
        step_metrics: dict[str, float],
        expired_units: dict[str, float] | None = None,
    ) -> dict:
        """Build the observation dict returned to the agent after each step/reset."""
        if expired_units is None:
            expired_units = {n: 0.0 for n in self.product_names}

        # Per-product inventory summary
        current_stock: dict[str, float] = {}
        avg_age: dict[str, float] = {}
        days_until_expiry: dict[str, int] = {}

        for name in self.product_names:
            batches = self._inventory.get(name, [])
            total_units = sum(b.units for b in batches)
            current_stock[name] = round(total_units, 2)

            if batches and total_units > 0:
                # Weighted average age
                weighted_age = sum(b.age * b.units for b in batches) / total_units
                avg_age[name] = round(weighted_age, 2)
                # Days until the oldest batch expires (most urgent)
                min_remaining = min(b.max_life - b.age for b in batches)
                days_until_expiry[name] = max(0, min_remaining)
            else:
                avg_age[name] = 0.0
                days_until_expiry[name] = 0

        # Pending deliveries summary per product
        pending_qty: dict[str, float] = {n: 0.0 for n in self.product_names}
        pending_eta: dict[str, int] = {n: 0 for n in self.product_names}
        for d in self._pending_deliveries:
            pending_qty[d.product_name] += d.actual_qty
            eta = d.arrive_on_day - self._current_day
            if pending_eta[d.product_name] == 0:
                pending_eta[d.product_name] = eta
            else:
                pending_eta[d.product_name] = min(pending_eta[d.product_name], eta)

        # Demand forecast (next 3 days) - agent can plan ahead
        demand_forecast: dict[str, list[float]] = {}
        if self._demand_gen is not None and self._current_day < self.episode_days:
            demand_forecast = self._demand_gen.peek_demand(
                self._current_day + 1, horizon=3
            )

        return {
            # Inventory state
            "current_stock": current_stock,
            "avg_age": avg_age,
            "days_until_expiry": days_until_expiry,
            # Orders in transit
            "pending_deliveries": {
                "qty": pending_qty,
                "eta_days": pending_eta,
            },
            # Demand info
            "demand_today": {n: round(v, 2) for n, v in demand_today.items()},
            "demand_forecast": demand_forecast,
            "expired_today": {n: round(v, 2) for n, v in expired_units.items()},
            # Time
            "current_day": self._current_day,
            "episode_days": self.episode_days,
            "days_remaining": self.episode_days - self._current_day,
            "done": self._done,
            # Reward signal
            "step_reward": round(step_reward, 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "step_metrics": step_metrics,
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close/cleanup environment resources. Required by OpenEnv interface."""
        pass

    # ------------------------------------------------------------------
    # Async variants (Required by OpenEnv)
    # ------------------------------------------------------------------

    async def reset_async(self, task_name: str | None = None, seed: int | None = None) -> PerishableObservation:
        """Async variant of reset. OpenEnv expects this method."""
        obs_dict = self.reset(task_name=task_name, seed=seed)
        return PerishableObservation(**obs_dict)

    async def step_async(self, action: PerishableAction) -> PerishableObservation:
        """Async variant of step. OpenEnv expects this method."""
        # Convert action object to dict if needed
        action_dict = action.order_quantities if isinstance(action, PerishableAction) else action
        obs_dict = self.step(action_dict)
        return PerishableObservation(**obs_dict)