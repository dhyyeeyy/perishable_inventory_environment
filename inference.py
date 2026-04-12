import asyncio
import json
import os
import sys
import textwrap
from typing import Dict, List, Optional

from openai import OpenAI

try:
    from Perishable_inventory.models import PerishableAction, PerishableObservation
    from Perishable_inventory.client import TestEnv
except ImportError:
    from models import PerishableAction, PerishableObservation
    from client import TestEnv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

IMAGE_NAME   = os.getenv("IMAGE_NAME")
HF_TOKEN      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://openrouter.ai/api/v1"
MODEL_NAME   = os.getenv("MODEL_NAME") or "meta-llama/Llama-3.3-70B-Instruct"
TASK_NAME    = os.getenv("PERISHABLE_INVENTORY_TASK")
BENCHMARK    = os.getenv("PERISHABLE_INVENTORY_BENCHMARK", "perishable_inventory")
TEMPERATURE  = 0.10   # lower = more deterministic, better for rule-following
MAX_TOKENS   = 1000

# ---------------------------------------------------------------------------
# Grader
# ---------------------------------------------------------------------------

try:
    try:
        from Perishable_inventory.server.grader import compute_score
    except ImportError:
        from server.grader import compute_score
except ImportError:
    _WEIGHTS = {
        "easy":   {"service": 0.40, "waste": 0.30, "reward": 0.30},
        "medium": {"service": 0.35, "waste": 0.30, "reward": 0.35},
        "hard":   {"service": 0.30, "waste": 0.35, "reward": 0.35},
    }

    def compute_score(state: dict, difficulty: str) -> dict:
        thresholds  = state.get("thresholds", {})
        performance = state.get("performance", {})
        cumulative  = state.get("cumulative_metrics", {})
        sls = performance.get("service_levels", {})
        wrs = performance.get("waste_rates", {})
        avg_service = sum(sls.values()) / len(sls) if sls else 0.0
        avg_waste   = sum(wrs.values()) / len(wrs) if wrs else 0.0
        cum_reward  = cumulative.get("cumulative_reward", 0.0)
        min_service = thresholds.get("min_service_level", 0.85)
        max_waste   = thresholds.get("max_waste_rate", 0.15)
        min_reward  = thresholds.get("min_cumulative_reward", 200.0)
        ss = min(avg_service / min_service, 1.0) if min_service > 0 else 1.0
        ws = min(max_waste  / avg_waste,   1.0) if avg_waste   > 0 else 1.0
        rs = min(max(cum_reward, 0.0) / min_reward, 1.0) if min_reward > 0 else 1.0
        w  = _WEIGHTS.get(difficulty, _WEIGHTS["easy"])
        final  = round(max(0.0, min(1.0, w["service"]*ss + w["waste"]*ws + w["reward"]*rs)), 4)
        passed = avg_service >= min_service and avg_waste <= max_waste and cum_reward >= min_reward
        return {
            "score": final, "passed": passed,
            "breakdown": {
                "service_score": round(ss, 4), "waste_score": round(ws, 4),
                "reward_score":  round(rs, 4),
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
# Logging
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: Dict, reward: float, done: bool, error: Optional[str]) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error or 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.4f} rewards={rewards_str}",
        flush=True,
    )

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""
You are a deterministic inventory control agent for a perishable grocery system.

OBJECTIVE:

KEY PRINCIPLE: Consistency over extremes. Small daily orders are better than large oscillating orders.

DECISION RULES FOR EACH PRODUCT:

1. Calculate effective stock:
   effective_stock = current_stock + pending_deliveries

2. Calculate average demand:
   avg_demand = mean(demand_forecast)

3. Calculate days of coverage:
   days_covered = effective_stock / avg_demand (if avg_demand > 0)

4. BASE ORDER QUANTITY (before adjustments):
   - If days_covered >= 3.0: base_order = 0 (well stocked)
   - If days_covered >= 2.0: base_order = 8 units (small)
   - If days_covered >= 1.0: base_order = 15 units (moderate)
   - If days_covered < 1.0: base_order = 25 units (large)

5. Apply ADJUSTMENTS to base_order:
   - Recent stockout penalty: multiply by 1.3
   - Recent waste cost: multiply by 0.7
   - Pending deliveries > 0: multiply by 0.8
   - Days until expiry < 3: multiply by 0.6
   - Days remaining <= 3: multiply by 0.5

6. FINAL ORDER CONSTRAINTS:
   - If avg_demand = 0: order = 0
   - If days_remaining = 1: order = 0 (no delivery time)
   - Final order: round to nearest 5 units (5, 10, 15, 20, 25, 30)
   - Maximum order: 40 units per product
   - Minimum order: 5 units (if base_order > 0)

CONSISTENCY RULES:
- Never order 0 for a product if days_covered < 2.0
- Never order more than 30 units if days_covered > 1.5
- Keep orders stable: avoid jumping between 0 and maximum
- When in doubt, order a small positive amount

OUTPUT FORMAT:
Return ONLY a JSON object. No markdown, no explanations.
Keys = exact product names from observation.
Values = non-negative integers (0-40 range).

Example: {"milk_pouch": 15, "bread": 10, "tomatoes": 20, "onions": 15}
""").strip()

# ---------------------------------------------------------------------------
# Prompt builder  — shows full 7-day (weekly) step history
# ---------------------------------------------------------------------------

def build_user_prompt(obs: PerishableObservation, last_reward: float,
                      history: List[str]) -> str:
    lines = [
        f"=== Day {obs.current_day}/{obs.episode_days}  "
        f"days_remaining={obs.days_remaining}  "
        f"last_reward={last_reward:+.2f}  cumulative={obs.cumulative_reward:.2f} ===",
        "",
        "── CURRENT INVENTORY STATE ──",
    ]

    for name in obs.current_stock:
        stock     = obs.current_stock[name]
        expiry    = obs.days_until_expiry.get(name, -1)
        pending   = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
        eta       = obs.pending_deliveries.get("eta_days", {}).get(name, 0)
        forecast  = obs.demand_forecast.get(name, [])
        dem_today = obs.demand_today.get(name, 0.0)
        avg_dem   = round(sum(forecast) / len(forecast), 1) if forecast else 0.0
        effective = stock + pending
        days_cov  = round(effective / avg_dem, 1) if avg_dem > 0 else float("inf")

        # Compute a plain-English stock status to guide the model
        if days_cov == float("inf"):
            status = "NO_DEMAND"
        elif days_cov >= 4.0:
            status = "WELL_STOCKED→order=0"
        elif days_cov >= 2.0:
            status = "ADEQUATE"
        else:
            status = "LOW→consider_ordering"

        expiry_note  = "no_expiry_data" if expiry == -1 else f"expires_in={expiry}d"
        pending_note = f"pending={pending:.0f}u_arrives_in={eta}d" if pending > 0 else "no_pending"

        lines.append(
            f"  {name}:"
            f" stock={stock:.1f}u  {expiry_note}  {pending_note}"
            f"  demand_today={dem_today:.1f}  forecast_3d={forecast}"
            f"  avg_dem={avg_dem}  effective={effective:.1f}"
            f"  days_covered={days_cov}  [{status}]"
        )

    # Last step metrics — ordering_cost explicitly shown
    m = obs.step_metrics
    lines += [
        "",
        "── LAST STEP METRICS ──",
        f"  revenue={m.get('revenue', 0):.2f}  "
        f"stockout_penalty={m.get('stockout_penalty', 0):.2f}  "
        f"waste_cost={m.get('waste_cost', 0):.2f}  "
        f"holding_cost={m.get('holding_cost', 0):.2f}  "
        f"ordering_cost={m.get('ordering_cost', 0):.2f}",
    ]

    # Full 7-day (weekly) history — the key enhancement
    lines += ["", "── LAST 7 DAYS HISTORY (most recent last) ──"]
    if history:
        week = history[-7:]
        for entry in week:
            lines.append(f"  {entry}")

        # Weekly pattern summary — helps model spot trends without re-reading all lines
        if len(history) >= 7:
            recent = history[-7:]
            total_stockout  = sum(float(e.split("stockout=")[1].split()[0]) for e in recent if "stockout=" in e)
            total_waste     = sum(float(e.split("waste=")[1].split()[0])    for e in recent if "waste=" in e)
            total_ordering  = sum(float(e.split("ordering=")[1].split()[0]) for e in recent if "ordering=" in e)
            lines += [
                "",
                f"  7-day totals → stockout_penalty={total_stockout:.2f}  "
                f"waste_cost={total_waste:.2f}  ordering_cost={total_ordering:.2f}",
            ]
    else:
        lines.append("  (episode start — no history yet)")

    lines += [
        "",
        "── YOUR TASK ──",
        "Apply consistency rules to each product:",
        "• Calculate days_covered = effective_stock / avg_demand",
        "• Base order: 0 (≥3.0d), 8u (≥2.0d), 15u (≥1.0d), 25u (<1.0d)",
        "• Adjust: stockout×1.3, waste×0.7, pending×0.8, expiry×0.6, end×0.5",
        "• Final: round to nearest 5 units, max 40u, min 5u (if >0)",
        "",
        "CONSISTENCY CHECKS:",
        "• Never order 0 if days_covered < 2.0",
        "• Never order >30u if days_covered > 1.5", 
        "• Keep orders stable - avoid 0→max oscillation",
        "",
        "OUTPUT: JSON only, exact product names, 0-40 range",
        "Example: {'milk_pouch': 15, 'bread': 10, 'tomatoes': 20}",
    ]
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------

def parse_llm_action(text: str, product_names: List[str]) -> Dict[str, int]:
    raw = text.strip()
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip().lstrip("json").strip()
            if part.startswith("{"):
                raw = part
                break
    start, end = raw.find("{"), raw.rfind("}") + 1
    if start != -1 and end > start:
        raw = raw[start:end]
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    orders: Dict[str, int] = {}
    for name in product_names:
        qty = parsed.get(name)
        try:
            orders[name] = max(0, int(float(qty))) if qty is not None else 0
        except (ValueError, TypeError):
            orders[name] = 0
    return orders

# ---------------------------------------------------------------------------
# Heuristic fallback  (reorder-point with ordering cost awareness)
# ---------------------------------------------------------------------------

_last_order_day: Dict[str, int] = {}


def generate_fallback_orders(obs: PerishableObservation) -> Dict[str, int]:
    """
    Reorder-point heuristic with ordering-cost awareness.
    Only triggers an order when days_covered < 2, and sizes batches
    large enough to justify the ordering_cost (target 5 days of stock).
    Cooldown prevents re-ordering while a delivery is already in transit.
    """
    global _last_order_day
    orders: Dict[str, int] = {}
    days_left   = max(obs.days_remaining, 0)
    current_day = obs.current_day
    metrics     = obs.step_metrics
    had_stockout = metrics.get("stockout_penalty", 0) > 0
    had_waste    = metrics.get("waste_cost", 0) > 0

    for name in obs.current_stock:
        stock    = obs.current_stock[name]
        forecast = obs.demand_forecast.get(name, [])
        avg_dem  = sum(forecast) / len(forecast) if forecast else obs.demand_today.get(name, 0.0)
        pending  = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
        eta      = obs.pending_deliveries.get("eta_days", {}).get(name, 3)
        expiry   = obs.days_until_expiry.get(name, -1)
        effective = stock + pending

        if avg_dem <= 0:
            orders[name] = 0
            continue

        days_covered = effective / avg_dem

        # Cooldown: skip if recent order is still in transit
        last_ordered    = _last_order_day.get(name, 0)
        delivery_window = max(eta, 2)
        if pending > 0 and (current_day - last_ordered) < delivery_window:
            orders[name] = 0
            continue

        # Don't order if well-stocked (saves ordering_cost)
        reorder_point = 3.0 if had_stockout else 2.0
        if days_covered >= reorder_point:
            orders[name] = 0
            continue

        # Expiry guard
        if expiry != -1 and expiry <= eta and stock > avg_dem * expiry:
            orders[name] = 0
            continue

        # Batch size: target 5 days to amortize ordering_cost
        target = min(5, days_left)
        if expiry != -1:
            target = min(target, expiry)
        target = max(target, 1)

        qty = max(0, int(round((target * avg_dem) - effective)))

        # Minimum batch: must be worth the ordering_cost
        min_batch = max(1, int(avg_dem * 0.5))
        if 0 < qty < min_batch:
            qty = min_batch

        if had_stockout and not had_waste:
            qty = int(qty * 1.3)
        elif had_waste and not had_stockout:
            qty = int(qty * 0.6)

        # Hard cap: never more than 10 days demand in one go
        qty = min(qty, int(avg_dem * 10))

        orders[name] = qty
        if qty > 0:
            _last_order_day[name] = current_day

    return orders


def reset_fallback_state() -> None:
    global _last_order_day
    _last_order_day = {}

# ---------------------------------------------------------------------------
# LLM query
# ---------------------------------------------------------------------------

def get_model_action(client: OpenAI, obs: PerishableObservation,
                     last_reward: float, history: List[str]) -> Dict[str, int]:
    product_names = list(obs.current_stock.keys())
    user_prompt   = build_user_prompt(obs, last_reward, history)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text   = (completion.choices[0].message.content or "").strip()
        orders = parse_llm_action(text, product_names)

        # All-zero is valid IF the model correctly identified everything is stocked.
        # But if the model failed to parse, fall back.
        if not orders:
            print("[DEBUG] LLM parse error → heuristic fallback", flush=True)
            return generate_fallback_orders(obs)

        # Sanity check: if LLM ordered for a product that is clearly overstocked, zero it.
        for name in product_names:
            stock    = obs.current_stock.get(name, 0)
            pending  = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
            forecast = obs.demand_forecast.get(name, [])
            avg_dem  = sum(forecast) / len(forecast) if forecast else 0.0
            if avg_dem > 0 and (stock + pending) / avg_dem >= 4.0:
                if orders.get(name, 0) > 0:
                    print(f"[DEBUG] Overriding LLM order for {name} (overstocked, days_covered >= 4)", flush=True)
                    orders[name] = 0

        return orders

    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return generate_fallback_orders(obs)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN or API_KEY not set", file=sys.stderr, flush=True)
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

    env = (
        await TestEnv.from_docker_image(IMAGE_NAME)
        if IMAGE_NAME
        else TestEnv("http://localhost:8000")
    )

    history:    List[str]   = []
    rewards:    List[float] = []
    steps_taken = 0
    score       = 0.0
    success     = False
    difficulty  = TASK_NAME.replace("_task", "")

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_fallback_state()
        result      = await env.reset(task_name=TASK_NAME)
        obs         = result.observation
        last_reward = 0.0

        for step in range(1, obs.episode_days + 1):
            if result.done or obs.done:
                break

            action_dict = get_model_action(client, obs, last_reward, history)
            action      = PerishableAction(order_quantities=action_dict)

            result = await env.step(action)
            obs    = result.observation

            reward = obs.step_reward if obs.step_reward != 0.0 else (result.reward or 0.0)
            done   = result.done or obs.done
            error  = None

            rewards.append(reward)
            steps_taken = step
            last_reward = reward

            log_step(step=step, action=action_dict, reward=reward, done=done, error=error)

            # Rich history entry — includes ordering_cost so weekly summary can total it
            m = obs.step_metrics
            history.append(
                f"Day {step:>3}: reward={reward:+8.2f} | "
                f"revenue={m.get('revenue', 0):8.2f} "
                f"stockout={m.get('stockout_penalty', 0):7.2f} "
                f"waste={m.get('waste_cost', 0):7.2f} "
                f"holding={m.get('holding_cost', 0):7.2f} "
                f"ordering={m.get('ordering_cost', 0):7.2f} | "
                f"ordered={action_dict}"
            )

            if done:
                break

        # Final score
        try:
            final_state = await env.state()
            grading     = compute_score(final_state, difficulty)
            score       = grading["score"]
            success     = grading["passed"]
        except Exception as e:
            print(f"[DEBUG] Grading failed: {e} — reward-only fallback", flush=True)
            score   = min(max(sum(rewards) / 200.0, 0.0), 1.0)
            success = score >= 0.5

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error (container cleanup): {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())