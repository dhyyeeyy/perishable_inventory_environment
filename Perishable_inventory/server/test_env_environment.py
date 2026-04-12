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
import os
import random
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openenv.core.env_server.interfaces import Environment

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(parent_dir)
from models import PerishableAction, PerishableObservation

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent / "grader" / "config_taks.json"


def load_task_config(task_name: str) -> dict:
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
    units: float
    age: int
    max_life: int


@dataclass
class PendingDelivery:
    product_name: str
    ordered_qty: float
    actual_qty: float
    arrive_on_day: int


# ---------------------------------------------------------------------------
# Demand Generator
# ---------------------------------------------------------------------------

class DemandGenerator:
    """
    Pre-generates the full episode demand for every product on every day.

    Calibration: initial_inventory should clear in (delivery_days_max + 3) days.
    If base_demand is within 0.5x-2.0x of that target, use it as-is.
    Otherwise average base_demand and target to avoid extremes.
    """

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
        self.rng = rng

        clearance_days = delivery_days_max + self.CLEARANCE_BUFFER
        self._calibrated_demand: dict[str, float] = {}
        for name, p in self.products.items():
            target = p["initial_inventory"] / clearance_days
            cal_factor = target / p["base_demand"]
            if 0.5 <= cal_factor <= 2.0:
                self._calibrated_demand[name] = p["base_demand"]
            else:
                self._calibrated_demand[name] = (p["base_demand"] + target) / 2

        self._demand_schedule: list[dict[str, float]] = []
        self._generate_full_episode()

    def _day_multiplier(self, day: int) -> float:
        multiplier = 1.0
        if (day - 1) % 7 in (5, 6):
            multiplier *= self.weekend_multiplier
        if day in self.festival_days:
            multiplier *= self.festival_multiplier
        return multiplier

    def _generate_full_episode(self):
        self._demand_schedule = []
        for day in range(1, self.episode_days + 1):
            day_mult = self._day_multiplier(day)
            day_demand: dict[str, float] = {}
            for name, base in self._calibrated_demand.items():
                noise_factor = 1.0 + self.rng.uniform(-self.noise, self.noise)
                day_demand[name] = max(0.0, base * noise_factor * day_mult)
            self._demand_schedule.append(day_demand)

    def get_demand(self, day: int) -> dict[str, float]:
        if day < 1 or day > self.episode_days:
            raise IndexError(f"Day {day} out of range [1, {self.episode_days}]")
        return dict(self._demand_schedule[day - 1])

    def peek_demand(self, day: int, horizon: int = 3) -> dict[str, list[float]]:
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
    OpenEnv-compatible perishable inventory environment.

    reset() and step() both return PerishableObservation (Pydantic model).
    step() accepts PerishableAction from OpenEnv routing OR a plain dict.
    state property returns a plain serializable dict.
    """

    def __init__(self, task_name: str = "easy_task", seed: int | None = None):
        self.task_name = task_name
        self.seed = seed
        self._load_config(task_name)

        # Pre-populate inventory so state never KeyErrors before reset()
        self._rng: random.Random = random.Random(seed)
        self._inventory: dict[str, list[Batch]] = {
            p["name"]: [Batch(units=float(p["initial_inventory"]), age=0, max_life=p["shelf_life"])]
            for p in self.products
        }
        self._pending_deliveries: list[PendingDelivery] = []
        self._demand_gen: DemandGenerator | None = None
        self._current_day: int = 0
        self._episode_id: str = ""
        self._done: bool = False

        # Pre-populated so state never KeyErrors before reset()
        self._cumulative_reward: float = 0.0
        self._total_revenue: float = 0.0
        self._total_waste_cost: float = 0.0
        self._total_stockout_penalty: float = 0.0
        self._total_holding_cost: float = 0.0
        self._total_ordering_cost: float = 0.0
        self._total_units_demanded: dict[str, float] = {n: 0.0 for n in self.product_names}
        self._total_units_sold: dict[str, float] = {n: 0.0 for n in self.product_names}
        self._total_units_expired: dict[str, float] = {n: 0.0 for n in self.product_names}

    def _load_config(self, task_name: str):
        task = load_task_config(task_name)
        self.cfg = task["config"]
        self.thresholds = task["thresholds"]
        self.difficulty = task.get("difficulty", task_name.split("_")[0])
        self.products: list[dict] = self.cfg["products"]
        self.product_names: list[str] = [p["name"] for p in self.products]
        self.product_map: dict[str, dict] = {p["name"]: p for p in self.products}
        self.episode_days: int = self.cfg["store"]["episode_days"]

        logistics = self.cfg["logistics"]
        self.delivery_days_range: tuple[int, int] = tuple(logistics["delivery_days"])
        snc = logistics["supplier_noise"]
        self.supplier_noise_range: tuple[float, float] = (
            (0.0, 0.0) if isinstance(snc, (int, float)) else tuple(snc)
        )

        rw = self.cfg["reward_weights"]
        self.holding_cost_per_unit_day: float = rw["holding_cost_per_unit_day"]
        self.waste_multiplier: float = rw["waste_multiplier"]
        self.stockout_multiplier: float = rw["stockout_multiplier"]

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self, task_name: str | None = None, seed: int | None = None) -> PerishableObservation:
        if task_name is not None and task_name != self.task_name:
            self.task_name = task_name
            self._load_config(task_name)

        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)

        self._episode_id = str(uuid.uuid4())
        self._current_day = 0
        self._done = False
        self._pending_deliveries = []

        self._cumulative_reward = 0.0
        self._total_revenue = 0.0
        self._total_waste_cost = 0.0
        self._total_stockout_penalty = 0.0
        self._total_holding_cost = 0.0
        self._total_ordering_cost = 0.0
        self._total_units_demanded = {n: 0.0 for n in self.product_names}
        self._total_units_sold = {n: 0.0 for n in self.product_names}
        self._total_units_expired = {n: 0.0 for n in self.product_names}

        self._inventory = {
            p["name"]: [Batch(units=float(p["initial_inventory"]), age=0, max_life=p["shelf_life"])]
            for p in self.products
        }

        self._demand_gen = DemandGenerator(
            products=self.products,
            demand_cfg=self.cfg["demand"],
            episode_days=self.episode_days,
            delivery_days_max=self.delivery_days_range[1],
            rng=self._rng,
        )

        return self._build_observation(
            step_reward=0.0,
            demand_today={n: 0.0 for n in self.product_names},
            step_metrics={"revenue": 0.0, "waste_cost": 0.0, "stockout_penalty": 0.0, "holding_cost": 0.0},
        )

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action: PerishableAction | dict) -> PerishableObservation:
        """
        Advance the environment by one day.
        Accepts PerishableAction (from OpenEnv routing) OR plain dict.
        """
        if self._demand_gen is None:
            self.reset()

        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        # Unwrap action — handles both PerishableAction and raw dict
        if isinstance(action, PerishableAction):
            order_quantities: dict[str, int] = action.order_quantities
        elif isinstance(action, dict):
            # Raw dict may be {"order_quantities": {...}} or just {"product": qty}
            order_quantities = action.get("order_quantities", action)
        else:
            order_quantities = {}

        self._current_day += 1
        day = self._current_day

        # ── 1. Age inventory; collect expired batches ─────────────────────────
        expired_units: dict[str, float] = {n: 0.0 for n in self.product_names}
        for name in self.product_names:
            surviving = []
            for batch in self._inventory[name]:
                batch.age += 1
                if batch.max_life - batch.age <= 0:
                    expired_units[name] += batch.units
                    self._total_units_expired[name] += batch.units
                else:
                    surviving.append(batch)
            self._inventory[name] = surviving

        # ── 2. Deliver pending orders due today ───────────────────────────────
        still_pending = []
        for delivery in self._pending_deliveries:
            if delivery.arrive_on_day <= day:
                p = self.product_map[delivery.product_name]
                self._inventory[delivery.product_name].append(
                    Batch(units=delivery.actual_qty, age=0, max_life=p["shelf_life"])
                )
            else:
                still_pending.append(delivery)
        self._pending_deliveries = still_pending

        # ── 3. Satisfy demand (FIFO) ──────────────────────────────────────────
        demand_today = self._demand_gen.get_demand(day)
        units_sold: dict[str, float] = {}
        lost_demand: dict[str, float] = {}

        for name in self.product_names:
            demand = demand_today[name]
            self._total_units_demanded[name] += demand
            remaining = demand
            sold = 0.0

            for batch in self._inventory[name]:
                if remaining <= 0:
                    break
                sell = min(batch.units, remaining)
                batch.units -= sell
                sold += sell
                remaining -= sell

            self._inventory[name] = [b for b in self._inventory[name] if b.units > 0]
            units_sold[name] = sold
            lost_demand[name] = max(0.0, remaining)
            self._total_units_sold[name] += sold

        # ── 4. Place new orders and calculate ordering cost --------------------
        step_ordering_cost = 0.0
        for name in self.product_names:
            qty = float(order_quantities.get(name, 0))
            if qty <= 0:
                continue
            p = self.product_map[name]
            qty = min(qty, float(p["max_order"]))
            
            # Calculate ordering cost (75% of purchase cost)
            ordering_cost = 0.25 * p["buy_price"] * qty
            step_ordering_cost += ordering_cost
            
            noise = self._rng.uniform(*self.supplier_noise_range)
            actual_qty = qty * (1.0 - noise)
            delivery_time = self._rng.randint(*self.delivery_days_range)
            self._pending_deliveries.append(
                PendingDelivery(
                    product_name=name,
                    ordered_qty=qty,
                    actual_qty=actual_qty,
                    arrive_on_day=day + delivery_time,
                )
            )

        self._total_ordering_cost += step_ordering_cost

        # ── 5. Compute reward ─────────────────────────────────────────────────
        step_revenue = 0.0
        step_stockout = 0.0
        step_holding = 0.0
        step_waste = 0.0

        for name in self.product_names:
            p = self.product_map[name]
            sp, bp, ml = p["sell_price"], p["buy_price"], p["shelf_life"]
            margin = sp - bp

            step_revenue += margin * units_sold[name]
            step_stockout += self.stockout_multiplier * margin * lost_demand[name]

            for batch in self._inventory[name]:
                age_fraction = 1.0 - ((batch.max_life - batch.age) / ml)
                step_holding += self.holding_cost_per_unit_day * bp * age_fraction * batch.units

            step_waste += self.waste_multiplier * bp * expired_units[name]

        step_reward = step_revenue - step_stockout - step_holding - step_waste - step_ordering_cost

        self._cumulative_reward += step_reward
        self._total_revenue += step_revenue
        self._total_stockout_penalty += step_stockout
        self._total_holding_cost += step_holding
        self._total_waste_cost += step_waste

        # ---- 6. Done check ----------------------------------------------------
        self._done = day >= self.episode_days

        return self._build_observation(
            step_reward=step_reward,
            demand_today=demand_today,
            step_metrics={
                "revenue": round(step_revenue, 4),
                "waste_cost": round(step_waste, 4),
                "stockout_penalty": round(step_stockout, 4),
                "holding_cost": round(step_holding, 4),
                "ordering_cost": round(step_ordering_cost, 4),
            },
            expired_units=expired_units,
            ordering_cost=step_ordering_cost,
        )

    # ------------------------------------------------------------------
    # State property
    # ------------------------------------------------------------------

    @property
    def state(self) -> dict:
        inventory_state: dict[str, Any] = {
            name: [
                {"units": round(b.units, 3), "age": b.age,
                 "max_life": b.max_life, "remaining_life": b.max_life - b.age}
                for b in self._inventory.get(name, [])
            ]
            for name in self.product_names
        }

        service_levels = {
            name: (
                round(self._total_units_sold.get(name, 0.0) / self._total_units_demanded[name], 4)
                if self._total_units_demanded.get(name, 0.0) > 0 else 1.0
            )
            for name in self.product_names
        }

        waste_rates = {
            name: round(
                self._total_units_expired.get(name, 0.0) /
                max(
                    self.product_map[name]["initial_inventory"]
                    + self._total_units_sold.get(name, 0.0)
                    + self._total_units_expired.get(name, 0.0),
                    1.0,
                ), 4
            )
            for name in self.product_names
        }

        return {
            "episode_id": self._episode_id,
            "task_name": self.task_name,
            "difficulty": self.difficulty,
            "current_day": self._current_day,
            "episode_days": self.episode_days,
            "done": self._done,
            "inventory": inventory_state,
            "pending_deliveries": [
                {
                    "product": d.product_name,
                    "ordered_qty": round(d.ordered_qty, 3),
                    "actual_qty": round(d.actual_qty, 3),
                    "arrive_on_day": d.arrive_on_day,
                    "days_until_arrival": max(0, d.arrive_on_day - self._current_day),
                }
                for d in self._pending_deliveries
            ],
            "cumulative_metrics": {
                "cumulative_reward": round(self._cumulative_reward, 4),
                "total_revenue": round(self._total_revenue, 4),
                "total_waste_cost": round(self._total_waste_cost, 4),
                "total_stockout_penalty": round(self._total_stockout_penalty, 4),
                "total_holding_cost": round(self._total_holding_cost, 4),
                "total_ordering_cost": round(self._total_ordering_cost, 4),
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
        ordering_cost: float = 0.0,
    ) -> PerishableObservation:
        if expired_units is None:
            expired_units = {n: 0.0 for n in self.product_names}

        current_stock, avg_age, days_until_expiry = {}, {}, {}
        for name in self.product_names:
            batches = self._inventory.get(name, [])
            total = sum(b.units for b in batches)
            current_stock[name] = round(total, 2)
            if batches and total > 0:
                avg_age[name] = round(sum(b.age * b.units for b in batches) / total, 2)
                days_until_expiry[name] = max(0, min(b.max_life - b.age for b in batches))
            else:
                avg_age[name] = 0.0
                days_until_expiry[name] = 0

        pending_qty: dict[str, float] = {n: 0.0 for n in self.product_names}
        pending_eta: dict[str, int] = {n: 0 for n in self.product_names}
        for d in self._pending_deliveries:
            pending_qty[d.product_name] += d.actual_qty
            eta = d.arrive_on_day - self._current_day
            pending_eta[d.product_name] = (
                eta if pending_eta[d.product_name] == 0
                else min(pending_eta[d.product_name], eta)
            )

        demand_forecast: dict[str, list[float]] = {}
        if self._demand_gen is not None and self._current_day < self.episode_days:
            demand_forecast = self._demand_gen.peek_demand(self._current_day + 1, horizon=3)

        return PerishableObservation(
            current_stock=current_stock,
            avg_age=avg_age,
            days_until_expiry=days_until_expiry,
            pending_deliveries={"qty": pending_qty, "eta_days": pending_eta},
            demand_today={n: round(v, 2) for n, v in demand_today.items()},
            demand_forecast=demand_forecast,
            expired_today={n: round(v, 2) for n, v in expired_units.items()},
            current_day=self._current_day,
            episode_days=self.episode_days,
            days_remaining=self.episode_days - self._current_day,
            done=self._done,
            step_reward=round(step_reward, 4),
            cumulative_reward=round(self._cumulative_reward, 4),
            step_metrics=step_metrics,
            ordering_cost=round(ordering_cost, 4),
        )

    # ------------------------------------------------------------------
    # Cleanup + Async variants
    # ------------------------------------------------------------------

    def close(self) -> None:
        pass

    async def reset_async(self, task_name: str | None = None, seed: int | None = None) -> PerishableObservation:
        return self.reset(task_name=task_name, seed=seed)

    async def step_async(self, action: PerishableAction) -> PerishableObservation:
        return self.step(action)