import asyncio
import json
import os
import sys
import textwrap
from typing import List, Optional, Dict, Tuple

from openai import OpenAI

from Perishable_inventory.models import PerishableAction, PerishableObservation
from Perishable_inventory.client import TestEnv

IMAGE_NAME   = os.getenv("IMAGE_NAME")
HF_TOKEN      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://openrouter.ai/api/v1"
MODEL_NAME   = os.getenv("MODEL_NAME") or "google/gemma-4-31b-it"
TASK_NAME    = os.getenv("PERISHABLE_INVENTORY_TASK", "easy_task")
BENCHMARK    = os.getenv("PERISHABLE_INVENTORY_BENCHMARK", "perishable_inventory")
TEMPERATURE  = 0.2
MAX_TOKENS   = 512
TASKS        = ["easy_task", "medium_task", "hard_task"]

# ── Debug mode ────────────────────────────────────────────────────────────────
# export DEBUG_MODE=1   →  full prompts + per-product decision table + step summary
# export DEBUG_MODE=0   →  clean production logs only
DEBUG_MODE: bool = os.getenv("DEBUG_MODE", "1") == "1"


def dbg(msg: str = "") -> None:
    if DEBUG_MODE:
        print(msg, flush=True)


def dbg_sep(title: str = "") -> None:
    if not DEBUG_MODE:
        return
    w = 72
    if title:
        pad = (w - len(title) - 2) // 2
        print(f"{'─' * pad} {title} {'─' * (w - pad - len(title) - 2)}", flush=True)
    else:
        print("─" * w, flush=True)


def dbg_prompt(system: str, user: str) -> None:
    """Print the exact messages being sent to the LLM this step."""
    if not DEBUG_MODE:
        return
    dbg_sep("FULL PROMPT SENT TO LLM")
    dbg("[SYSTEM]")
    for line in system.splitlines():
        dbg(f"  {line}")
    dbg()
    dbg("[USER]")
    for line in user.splitlines():
        dbg(f"  {line}")
    dbg_sep()


def dbg_decision_audit(
    obs: PerishableObservation,
    llm_raw: Dict,
    final_orders: Dict[str, int],
    source: str,
) -> None:
    """
    Table showing per-product: stock | pending | effective | avg_demand |
    days_covered | expiry | LLM qty | final qty | notes.

    Makes it instantly visible why the LLM ordered 0 for a product
    that needed stock, or why the fallback overrode the LLM.
    """
    if not DEBUG_MODE:
        return
    dbg_sep("DECISION AUDIT")
    dbg(f"  Source: {source}")
    dbg(
        f"  {'Product':<14} {'Stock':>7} {'Pending':>8} {'Eff':>7} "
        f"{'AvgDem':>7} {'DaysCov':>8} {'Expiry':>7} "
        f"{'LLM':>6} {'Final':>6}  Notes"
    )
    dbg("  " + "-" * 88)
    for name in obs.current_stock:
        stock    = obs.current_stock[name]
        pending  = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
        forecast = obs.demand_forecast.get(name, [])
        avg_dem  = round(sum(forecast) / len(forecast), 1) if forecast else 0.0
        effective = stock + pending
        days_cov = f"{effective / avg_dem:.1f}" if avg_dem > 0 else "inf"
        expiry   = obs.days_until_expiry.get(name, 0)
        llm_qty  = llm_raw.get(name, "–")
        final_qty = final_orders.get(name, 0)

        notes = []
        if isinstance(llm_qty, int) and llm_qty == 0 and final_qty > 0:
            notes.append("LLM=0 → overridden by fallback")
        if avg_dem > 0 and effective / avg_dem < 1.5 and final_qty == 0:
            notes.append("⚠ LOW STOCK, no order!")
        if avg_dem > 0 and effective / avg_dem > 10:
            notes.append("overstocked")
        if expiry <= 2 and stock > avg_dem:
            notes.append("⚠ expiry imminent")

        dbg(
            f"  {name:<14} {stock:>7.1f} {pending:>8.1f} {effective:>7.1f} "
            f"{avg_dem:>7.1f} {days_cov:>8} {expiry:>7} "
            f"{str(llm_qty):>6} {final_qty:>6}  {', '.join(notes)}"
        )
    dbg_sep()


def dbg_step_summary(
    step: int,
    reward: float,
    cumulative: float,
    metrics: Dict,
    rewards_so_far: List[float],
) -> None:
    """Running reward table printed after every step."""
    if not DEBUG_MODE:
        return
    n   = len(rewards_so_far)
    avg = sum(rewards_so_far) / n if n else 0.0
    neg = sum(1 for r in rewards_so_far if r < 0)
    dbg_sep("STEP SUMMARY")
    dbg(
        f"  step={step}  reward={reward:+.2f}  cumulative={cumulative:.2f}  "
        f"avg_per_step={avg:.2f}  negative_steps={neg}/{n}"
    )
    dbg(
        f"  revenue={metrics.get('revenue', 0):.2f}  "
        f"stockout={metrics.get('stockout_penalty', 0):.2f}  "
        f"waste={metrics.get('waste_cost', 0):.2f}  "
        f"holding={metrics.get('holding_cost', 0):.2f}  "
        f"ordering={metrics.get('ordering_cost', 0):.2f}"
    )
    if reward < 0:
        cost_keys = ["stockout_penalty", "waste_cost", "holding_cost"]
        dom = max(cost_keys, key=lambda k: metrics.get(k, 0))
        dbg(f"  ⚠ NEGATIVE REWARD  dominant cost: {dom} = {metrics.get(dom, 0):.2f}")
        dbg(f"    → LLM may zero-out next step. Heuristic fallback will engage if it does.")
    dbg_sep()


# ---------------------------------------------------------------------------
# Task config
# ---------------------------------------------------------------------------

TASK_CONFIG = {
    "easy_task":   {"min_cumulative_reward": 200.0,  "max_waste_rate": 0.15, "min_service_level": 0.85},
    "medium_task": {"min_cumulative_reward": 1000.0, "max_waste_rate": 0.20, "min_service_level": 0.80},
    "hard_task":   {"min_cumulative_reward": 2000.0, "max_waste_rate": 0.25, "min_service_level": 0.75},
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an inventory management AI for a perishable goods store.
    Your goal is to maximize profit by:
    1. Meeting customer demand (avoid stockouts)
    2. Minimizing waste (avoid over-ordering perishables)
    3. Keeping holding costs low (don't hoard inventory)
    4. Minimizing ordering costs (each order has a 2% transaction fee)
    
    Each day you must decide order quantities for each product.
    
    OBSERVATION includes:
    - current_stock: current inventory per product
    - avg_age: average age of inventory (older = higher risk)
    - days_until_expiry: how soon stock expires
    - demand_today: today's customer demand
    - demand_forecast: next 3 days demand prediction
    - pending_deliveries: incoming stock
    - step_metrics: today's performance (revenue, waste, stockout, holding, ordering costs)
    - ordering_cost: cost incurred from today's orders (2% of purchase value)
    
    DECISION STRATEGY:
    - If days_until_expiry is low, reduce orders (risk of waste)
    - If demand_forecast shows increasing trend, increase orders
    - If step_metrics show stockout_penalty > 0, increase orders
    - Consider ordering_cost when deciding order frequency and quantity
    - Balance margin (high-margin items can absorb holding costs)
    - Consider pending deliveries to avoid over-ordering
    - Batch orders when possible to reduce transaction costs
    
    Return valid JSON only: {"product_name": quantity, ...}
    Include all products from observation.
    Do NOT include commentary, explanations, or markdown.

    Step 2 — Average daily demand:
        avg_demand = mean(demand_forecast)   [3-day forecast is given]

    Step 3 — Current coverage:
        days_covered = effective / avg_demand

    Step 4 — Target coverage:
        Normal case:          target = 4 days
        expires_in <= 2 days: target = min(4, expires_in)
        days_remaining <= 4:  target = days_remaining

    Step 5 — Raw order:
        needed = (target * avg_demand) - effective
        order  = max(0, round(needed))

    Step 6 — Adjust for last-step results (from LAST STEP METRICS):
        stockout_penalty > 0  →  order *= 1.25   (you ran short, order more)
        waste_cost > 0        →  order *= 0.75   (you over-ordered, order less)
        Both nonzero          →  keep order unchanged

    Step 7 — Hard constraints:
        order = max(0, order)
        Do NOT output 0 for every product unless days_remaining = 0.

    ════════════════════════════════════════════════════════
    OUTPUT FORMAT — STRICT
    ════════════════════════════════════════════════════════
    Return ONLY a single JSON object. No markdown. No explanation. No code fences.
    Keys must be the EXACT product names from the observation.
    Values must be non-negative integers.

    Example: {"tomatoes": 40, "onions": 25, "potatoes": 55, "cucumber": 18}
    """
).strip()

# ---------------------------------------------------------------------------
# Standard logging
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
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} "
        f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
        flush=True,
    )

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_user_prompt(
    obs: PerishableObservation,
    last_reward: float,
    step_history: List[str],
) -> str:
    lines = [
        f"=== Day {obs.current_day}/{obs.episode_days}  "
        f"days_remaining={obs.days_remaining}  "
        f"last_reward={last_reward:+.2f}  cumulative={obs.cumulative_reward:.2f} ===",
        "",
        "INVENTORY STATE:",
    ]

    for name in obs.current_stock:
        stock    = obs.current_stock[name]
        age      = obs.avg_age.get(name, 0.0)
        expiry   = obs.days_until_expiry.get(name, 0)
        pending  = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
        eta      = obs.pending_deliveries.get("eta_days", {}).get(name, 0)
        forecast = obs.demand_forecast.get(name, [])
        dem_today = obs.demand_today.get(name, 0.0)
        avg_dem  = round(sum(forecast) / len(forecast), 1) if forecast else 0.0
        effective = stock + pending
        days_cov = round(effective / avg_dem, 1) if avg_dem > 0 else float("inf")

        pending_note = f"pending={pending:.0f}u_in_{eta}d" if pending > 0 else "no_pending"
        lines.append(
            f"  {name}: stock={stock:.1f} age={age:.1f}d expires_in={expiry}d "
            f"{pending_note} demand_today={dem_today:.1f} "
            f"forecast={forecast} avg_dem={avg_dem} "
            f"effective={effective:.1f} days_covered={days_cov}"
        )

    lines += [
        "",
        f"LAST STEP METRICS: {obs.step_metrics}",
        f"ORDERING COST: {obs.ordering_cost:.2f}",
        "",
        "RECENT HISTORY (last 3 steps):",
    ]
    for entry in (step_history[-3:] if step_history else ["(episode start – no history)"]):
        lines.append(f"  {entry}")

    lines += ["", "Output the JSON order for ALL products above. JSON only, no other text."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------

def parse_llm_action(
    text: str, product_names: List[str]
) -> Tuple[Dict[str, int], str]:
    """
    Returns (orders, status) where status is 'ok' | 'all_zero' | 'parse_error'.
    """
    raw = text.strip()

    # Strip markdown fences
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
    except Exception as e:
        dbg(f"[DEBUG] JSON parse error: {e}  raw='{text[:120]}'")
        return {}, "parse_error"

    orders: Dict[str, int] = {}
    missing = []
    for name in product_names:
        qty = parsed.get(name)
        if qty is None:
            missing.append(name)
            orders[name] = 0
        else:
            try:
                orders[name] = max(0, int(float(qty)))
            except (ValueError, TypeError):
                orders[name] = 0

    if missing:
        dbg(f"[DEBUG] LLM omitted products: {missing} → set to 0")

    status = "all_zero" if sum(orders.values()) == 0 else "ok"
    return orders, status


# ---------------------------------------------------------------------------
# Heuristic fallback
# ---------------------------------------------------------------------------

def generate_fallback_orders(obs: PerishableObservation) -> Dict[str, int]:
    """
    Coverage-based heuristic. Targets 4 days of stock.
    Used when the LLM fails, outputs zeros, or raises an exception.
    """
    orders: Dict[str, int] = {}
    days_left = max(obs.days_remaining, 0)
    metrics   = obs.step_metrics

    for name in obs.current_stock:
        stock    = obs.current_stock[name]
        forecast = obs.demand_forecast.get(name, [])
        avg_dem  = sum(forecast) / len(forecast) if forecast else obs.demand_today.get(name, 10.0)
        pending  = obs.pending_deliveries.get("qty", {}).get(name, 0.0)
        expiry   = obs.days_until_expiry.get(name, 99)

        effective = stock + pending
        target    = min(4, days_left)
        if expiry <= 2:
            target = min(target, expiry)

        qty = max(0, int(round((target * avg_dem) - effective)))

        # Mirror system-prompt adjustment rules
        if metrics.get("stockout_penalty", 0) > 0 and qty > 0:
            qty = int(qty * 1.25)
        elif metrics.get("waste_cost", 0) > 0 and qty > 0:
            qty = int(qty * 0.75)

        orders[name] = qty

    return orders


# ---------------------------------------------------------------------------
# LLM query + routing
# ---------------------------------------------------------------------------

def get_model_action(
    client: OpenAI,
    obs: PerishableObservation,
    last_reward: float,
    step_history: List[str],
) -> Dict[str, int]:
    product_names = list(obs.current_stock.keys())
    user_prompt   = build_user_prompt(obs, last_reward, step_history)

    dbg_prompt(SYSTEM_PROMPT, user_prompt)  # full prompt visible in DEBUG_MODE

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
        text = (completion.choices[0].message.content or "").strip()
        print(f"[DEBUG] LLM raw response: {text}", flush=True)

        llm_orders, status = parse_llm_action(text, product_names)

        if status == "ok":
            source = "LLM"
            final  = llm_orders
        elif status == "all_zero":
            dbg("[DEBUG] LLM returned all-zero order – will apply heuristic fallback")
            print("[DEBUG] Switching to heuristic fallback", flush=True)
            source = "heuristic (LLM all-zero)"
            final  = generate_fallback_orders(obs)
        else:
            print("[DEBUG] Switching to heuristic fallback", flush=True)
            source = "heuristic (parse error)"
            final  = generate_fallback_orders(obs)

        dbg_decision_audit(obs, llm_orders, final, source)
        return final

    except Exception as exc:
        print(f"[DEBUG] LLM request failed: {repr(exc)}", flush=True)
        fallback = generate_fallback_orders(obs)
        dbg_decision_audit(obs, {}, fallback, "heuristic (LLM exception)")
        return fallback


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def calculate_score(
    task: str,
    cumulative_reward: float,
    waste_rate: float,
    service_level: float,
) -> Tuple[float, bool]:
    t = TASK_CONFIG[task]
    reward_score    = min(max(cumulative_reward / t["min_cumulative_reward"], 0.0), 1.0)
    waste_penalty   = max(0.0, (waste_rate - t["max_waste_rate"]) / t["max_waste_rate"]) * 0.3
    service_penalty = max(0.0, (t["min_service_level"] - service_level) / t["min_service_level"]) * 0.2
    score = min(max(reward_score - waste_penalty - service_penalty, 0.0), 1.0)
    return score, score >= 0.5


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

async def run_task(
    client: OpenAI,
    task_name: str,
) -> Tuple[bool, int, float, List[float]]:
    print(f"[DEBUG] Starting task: {task_name}", flush=True)

    env: Optional[TestEnv] = None
    rewards:      List[float] = []
    steps_taken   = 0
    cumulative    = 0.0
    total_waste   = 0.0
    total_demand  = 0.0
    total_sales   = 0.0
    success       = False
    score         = 0.0

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        env = (
            await TestEnv.from_docker_image(IMAGE_NAME)
            if IMAGE_NAME
            else TestEnv("http://localhost:8000")
        )

        result      = await env.reset(task_name=task_name)
        obs         = result.observation
        step_history: List[str] = []
        last_reward = 0.0

        for step in range(1, obs.episode_days + 1):
            if result.done or obs.done:
                break

            action_dict = get_model_action(client, obs, last_reward, step_history)
            action      = PerishableAction(order_quantities=action_dict)

            result = await env.step(action)
            obs    = result.observation

            # obs.step_reward is always populated server-side.
            # result.reward can be None when the HTTP server omits the
            # top-level "reward" key — fixed in client.py, but guarded here too.
            reward = obs.step_reward if obs.step_reward != 0.0 else (result.reward or 0.0)
            done   = result.done or obs.done

            rewards.append(reward)
            cumulative  += reward
            steps_taken  = step
            last_reward  = reward

            for name, demand in obs.demand_today.items():
                total_demand += demand
                sold          = demand - obs.expired_today.get(name, 0.0)
                total_sales  += min(max(sold, 0.0), demand)
            total_waste += sum(obs.expired_today.values())

            log_step(step=step, action=action_dict, reward=reward, done=done, error=None)

            metrics = obs.step_metrics
            step_history.append(
                f"Day {step}: ordered={action_dict} reward={reward:+.2f} "
                f"revenue={metrics.get('revenue', 0):.2f} "
                f"stockout={metrics.get('stockout_penalty', 0):.2f} "
                f"waste={metrics.get('waste_cost', 0):.2f} "
                f"holding={metrics.get('holding_cost', 0):.2f}"
            )

            dbg_step_summary(step, reward, cumulative, metrics, rewards)

            if done:
                break

        waste_rate    = total_waste  / max(total_demand, 1.0)
        service_level = total_sales  / max(total_demand, 1.0)
        score, success = calculate_score(task_name, cumulative, waste_rate, service_level)

        print(
            f"[DEBUG] Episode done — cumulative={cumulative:.2f}  "
            f"waste_rate={waste_rate:.3f}  service={service_level:.3f}  score={score:.3f}",
            flush=True,
        )

    except Exception as e:
        import traceback
        print(f"[DEBUG] Exception in task {task_name}: {e}", flush=True)
        traceback.print_exc()

    finally:
        if env:
            try:
                await env.close()
            except Exception as e:
                print(f"[DEBUG] env.close() error: {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return success, steps_taken, score, rewards


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    if not HF_TOKEN:
        print("[ERROR] HF_TOKEN or API_KEY not set", file=sys.stderr, flush=True)
        sys.exit(1)
    if TASK_NAME not in TASKS:
        print(f"[ERROR] Invalid TASK_NAME '{TASK_NAME}'. Must be one of {TASKS}", file=sys.stderr, flush=True)
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    success, _, _, _ = await run_task(client, TASK_NAME)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    asyncio.run(main())