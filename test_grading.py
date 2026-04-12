#!/usr/bin/env python3
"""
test_grading.py - Non-LLM inference tester for grading system
=================================================================
Tests the perishable inventory environment grading system using simple heuristics.
Runs synchronously against a local uvicorn server.

Prerequisites:
    uvicorn server.app:app --host 0.0.0.0 --port 8000

Run:
    python test_grading.py
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import httpx

# ---------------------------------------------------------------------------
# Simple HTTP client (bypasses OpenEnv client complexities)
# ---------------------------------------------------------------------------

class InventoryHTTPClient:
    """
    Thin synchronous HTTP wrapper around the FastAPI endpoints.
    Uses httpx directly — no OpenEnv client abstraction needed for testing.
    """

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=30.0)

    def health(self) -> dict:
        r = self._client.get(f"{self.base_url}/health")
        r.raise_for_status()
        return r.json()

    def reset(self, task_name: str | None = None) -> dict:
        payload = {}
        if task_name:
            payload["task_name"] = task_name
        r = self._client.post(f"{self.base_url}/reset", json=payload)
        r.raise_for_status()
        data = r.json()
        # OpenEnv wraps observation in {"observation": {...}}
        return data.get("observation", data)

    def step(self, order_quantities: dict) -> dict:
        payload = {"action": {"order_quantities": order_quantities}}
        r = self._client.post(f"{self.base_url}/step", json=payload)
        r.raise_for_status()
        data = r.json()
        return data.get("observation", data)

    def state(self) -> dict:
        r = self._client.get(f"{self.base_url}/state")
        r.raise_for_status()
        return r.json()

    def close(self):
        self._client.close()


# ---------------------------------------------------------------------------
# Heuristic policy
# ---------------------------------------------------------------------------

class HeuristicPolicy:
    """
    Simple heuristic ordering policy.

    Strategy:
    - Look at 3-day demand forecast for each product
    - Compute effective stock = current_stock + pending_deliveries
    - Order enough to cover `target_days` of avg demand
    - Skip ordering if effective stock already covers target days
    - Skip ordering if product expires before delivery would arrive
    """

    def __init__(self, product_names: List[str], delivery_days: int = 2):
        self.product_names = product_names
        self.delivery_days = delivery_days  # min delivery time to check expiry

    def decide_orders(self, obs: dict) -> Dict[str, int]:
        orders = {}

        current_stock    = obs.get("current_stock", {})
        pending          = obs.get("pending_deliveries", {})
        pending_qty      = pending.get("qty", {})
        days_until_expiry = obs.get("days_until_expiry", {})
        demand_forecast  = obs.get("demand_forecast", {})
        days_remaining   = obs.get("days_remaining", 0)

        for name in self.product_names:
            forecast = demand_forecast.get(name, [])
            avg_demand = sum(forecast) / len(forecast) if forecast else 0.0

            if avg_demand <= 0:
                orders[name] = 0
                continue

            stock        = current_stock.get(name, 0.0)
            in_transit   = pending_qty.get(name, 0.0)
            effective    = stock + in_transit
            expiry_days  = days_until_expiry.get(name, 999)

            # Don't order if delivery would arrive after product expires
            if expiry_days <= self.delivery_days and stock > avg_demand:
                orders[name] = 0
                continue

            # Target: cover 4 days or remaining episode, whichever is shorter
            target_days  = min(4, days_remaining)
            target_stock = avg_demand * target_days

            needed = max(0.0, target_stock - effective)

            # Don't order if already well-stocked (3+ days of demand)
            if effective >= avg_demand * 3:
                needed = 0.0

            orders[name] = int(round(needed))

        return orders


# ---------------------------------------------------------------------------
# Grading logic (mirrors grader.py but standalone for testing)
# ---------------------------------------------------------------------------

DIFFICULTY_WEIGHTS = {
    "easy":   {"service": 0.40, "waste": 0.30, "reward": 0.30},
    "medium": {"service": 0.35, "waste": 0.30, "reward": 0.35},
    "hard":   {"service": 0.30, "waste": 0.35, "reward": 0.35},
}


def compute_score(state: dict, difficulty: str) -> dict:
    thresholds  = state.get("thresholds", {})
    performance = state.get("performance", {})
    cumulative  = state.get("cumulative_metrics", {})

    service_levels = performance.get("service_levels", {})
    waste_rates    = performance.get("waste_rates", {})

    avg_service = sum(service_levels.values()) / len(service_levels) if service_levels else 0.0
    avg_waste   = sum(waste_rates.values()) / len(waste_rates) if waste_rates else 0.0
    cum_reward  = cumulative.get("cumulative_reward", 0.0)

    min_service = thresholds.get("min_service_level", 0.85)
    max_waste   = thresholds.get("max_waste_rate", 0.15)
    min_reward  = thresholds.get("min_cumulative_reward", 200.0)

    service_score = min(avg_service / min_service, 1.0) if min_service > 0 else 1.0
    waste_score   = (min(max_waste / avg_waste, 1.0) if avg_waste > 0 else 1.0)
    reward_score  = min(max(cum_reward, 0.0) / min_reward, 1.0) if min_reward > 0 else 1.0

    w = DIFFICULTY_WEIGHTS.get(difficulty, DIFFICULTY_WEIGHTS["easy"])
    final = w["service"] * service_score + w["waste"] * waste_score + w["reward"] * reward_score
    final = round(max(0.0, min(1.0, final)), 4)

    return {
        "score":   final,
        "passed":  avg_service >= min_service and avg_waste <= max_waste and cum_reward >= min_reward,
        "breakdown": {
            "service_score":     round(service_score, 4),
            "waste_score":       round(waste_score, 4),
            "reward_score":      round(reward_score, 4),
            "avg_service_level": round(avg_service, 4),
            "avg_waste_rate":    round(avg_waste, 4),
            "cumulative_reward": round(cum_reward, 4),
        },
        "threshold_checks": {
            "service_passed": avg_service >= min_service,
            "waste_passed":   avg_waste   <= max_waste,
            "reward_passed":  cum_reward  >= min_reward,
        },
    }


# ---------------------------------------------------------------------------
# Single task test runner
# ---------------------------------------------------------------------------

def run_task_test(task_name: str, base_url: str = "http://localhost:8000"):
    difficulty = task_name.replace("_task", "")  # "easy_task" → "easy"

    print(f"\n{'='*80}")
    print(f"TASK: {task_name.upper()}  |  Difficulty: {difficulty}")
    print(f"{'='*80}")

    env = InventoryHTTPClient(base_url)

    try:
        # ── Health check ──────────────────────────────────────────────────────
        health = env.health()
        print(f"Server: {health}")

        # ── Reset ─────────────────────────────────────────────────────────────
        obs = env.reset(task_name=task_name)
        product_names = list(obs.get("current_stock", {}).keys())
        episode_days  = obs.get("episode_days", 45)

        policy = HeuristicPolicy(product_names)

        print(f"\nEpisode days : {episode_days}")
        print(f"Products     : {len(product_names)}")
        print(f"Initial stock: {sum(obs.get('current_stock', {}).values()):.0f} total units")

        # ── Episode loop ──────────────────────────────────────────────────────
        step_rewards = []

        for step in range(1, episode_days + 1):
            orders  = policy.decide_orders(obs)
            obs     = env.step(orders)

            step_reward = obs.get("step_reward", 0.0)
            step_rewards.append(step_reward)
            metrics = obs.get("step_metrics", {})

            # Print every 10 steps + first + last
            if step == 1 or step % 10 == 0 or obs.get("done", False):
                print(f"\n  Day {step:3d} | "
                      f"reward={step_reward:+8.2f} | "
                      f"cumulative={obs.get('cumulative_reward', 0):+10.2f} | "
                      f"stock={sum(obs.get('current_stock', {}).values()):6.0f}u | "
                      f"revenue={metrics.get('revenue', 0):+8.2f} | "
                      f"waste={metrics.get('waste_cost', 0):6.2f} | "
                      f"stockout={metrics.get('stockout_penalty', 0):6.2f}")

            if obs.get("done", False):
                break

        # ── Final state + grading ─────────────────────────────────────────────
        print(f"\n{'─'*80}")
        print("GRADING RESULTS")
        print(f"{'─'*80}")

        state  = env.state()
        result = compute_score(state, difficulty)

        cum = state.get("cumulative_metrics", {})
        perf = state.get("performance", {})
        thresh = state.get("thresholds", {})

        print(f"\nCumulative Metrics:")
        print(f"  Cumulative Reward : {cum.get('cumulative_reward', 0):+10.2f}  "
              f"(threshold: {thresh.get('min_cumulative_reward', '?'):>8})")
        print(f"  Total Revenue     : {cum.get('total_revenue', 0):+10.2f}")
        print(f"  Total Waste Cost  : {cum.get('total_waste_cost', 0):+10.2f}")
        print(f"  Total Stockout    : {cum.get('total_stockout_penalty', 0):+10.2f}")
        print(f"  Total Holding Cost: {cum.get('total_holding_cost', 0):+10.2f}")

        print(f"\nPerformance per Product:")
        sls = perf.get("service_levels", {})
        wrs = perf.get("waste_rates", {})
        for name in product_names:
            sl = sls.get(name, 0.0)
            wr = wrs.get(name, 0.0)
            print(f"  {name:18}: service={sl:.3f}  waste={wr:.3f}")

        bd = result["breakdown"]
        tc = result["threshold_checks"]
        print(f"\nNormalized Scores:")
        print(f"  Service Score : {bd['service_score']:.4f}  "
              f"(avg service={bd['avg_service_level']:.3f}, "
              f"threshold={thresh.get('min_service_level', '?')})  "
              f"{'✓' if tc['service_passed'] else '✗'}")
        print(f"  Waste Score   : {bd['waste_score']:.4f}  "
              f"(avg waste={bd['avg_waste_rate']:.3f}, "
              f"threshold={thresh.get('max_waste_rate', '?')})  "
              f"{'✓' if tc['waste_passed'] else '✗'}")
        print(f"  Reward Score  : {bd['reward_score']:.4f}  "
              f"(cumulative={bd['cumulative_reward']:.2f}, "
              f"threshold={thresh.get('min_cumulative_reward', '?')})  "
              f"{'✓' if tc['reward_passed'] else '✗'}")

        print(f"\n{'─'*40}")
        print(f"  FINAL SCORE : {result['score']:.4f} / 1.0000")
        print(f"  RESULT      : {'✅ PASS' if result['passed'] else '❌ FAIL'}")
        print(f"{'─'*40}")

        return result

    except httpx.ConnectError:
        print(f"\n✗ Cannot connect to {base_url}")
        print("  Start the server first: uvicorn server.app:app --host 0.0.0.0 --port 8000")
        return None
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    BASE_URL = "http://localhost:8000"
    TASKS    = ["easy_task", "medium_task", "hard_task"]

    print("PERISHABLE INVENTORY - GRADING SYSTEM TEST")
    print("Heuristic policy (no LLM), synchronous HTTP client")
    print(f"Server: {BASE_URL}\n")

    results = {}
    for task in TASKS:
        result = run_task_test(task, BASE_URL)
        if result:
            results[task] = result

    # ── Summary table ─────────────────────────────────────────────────────────
    if results:
        print(f"\n{'='*80}")
        print("SUMMARY")
        print(f"{'='*80}")
        print(f"  {'Task':<15} {'Score':>8}  {'Pass?':>6}  {'Service':>8}  {'Waste':>8}  {'Reward':>8}")
        print(f"  {'─'*14} {'─'*8}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*8}")
        for task, r in results.items():
            bd = r["breakdown"]
            print(f"  {task:<15} {r['score']:>8.4f}  "
                  f"{'PASS' if r['passed'] else 'FAIL':>6}  "
                  f"{bd['service_score']:>8.4f}  "
                  f"{bd['waste_score']:>8.4f}  "
                  f"{bd['reward_score']:>8.4f}")


if __name__ == "__main__":
    main()