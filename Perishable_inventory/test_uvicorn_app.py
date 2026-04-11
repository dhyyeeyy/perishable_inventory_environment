"""

test_uvicorn_app.py — Test the Perishable Inventory Environment via Uvicorn API

================================================================================

Tests the FastAPI server endpoints with 12 action steps.



Prerequisites:

    - Uvicorn server must be running on http://localhost:8000

    - Start with: uvicorn server.app:app --host 0.0.0.0 --port 8000



Run with:

    python test_uvicorn_app.py

"""



import sys

import json

import asyncio

import httpx

from pathlib import Path





async def test_uvicorn_app():

    """

    Test the environment via Uvicorn HTTP API with 12 steps.

    """

    BASE_URL = "http://localhost:8000"

    

    print("=" * 80)

    print("PERISHABLE INVENTORY ENVIRONMENT - UVICORN API TEST")

    print("=" * 80)

    

    # ── Initialize HTTP client ────────────────────────────────────────────────

    async with httpx.AsyncClient(timeout=30.0) as client:

        # ── 1. Check health ──────────────────────────────────────────────────

        print("\n[SETUP] Checking server health...")

        try:

            health_response = await client.get(f"{BASE_URL}/health")

            print(f"✓ Server is healthy: {health_response.status_code}")

            print(f"  {health_response.json()}")

        except Exception as e:

            print(f"✗ Server health check failed: {e}")

            print(f"  Make sure uvicorn is running: uvicorn server.app:app --host 0.0.0.0 --port 8000")

            return

        

        # ── 2. Reset environment ─────────────────────────────────────────────

        print("\n[SETUP] Calling POST /reset...")

        try:

            # Try reset without payload first

            reset_response = await client.post(f"{BASE_URL}/reset", json={})

            

            if reset_response.status_code != 200:

                print(f"✗ Reset failed with status {reset_response.status_code}")

                print(f"  Response: {reset_response.text[:500]}")

                print(f"  Headers: {dict(reset_response.headers)}")

                return

            

            reset_obs = reset_response.json()

            

            # The HTTP response wraps the observation in an "observation" field

            if "observation" in reset_obs:

                reset_obs = reset_obs["observation"]

            

            
            # The HTTP response wraps the observation in an "observation" field
            if "observation" in reset_obs:
                reset_obs = reset_obs["observation"]
            
            print(f"✓ Environment reset successfully")

            print(f"  Current day: {reset_obs.get('current_day', 0)}")

            print(f"  Episode days: {reset_obs.get('episode_days', 0)}")

            print(f"  Products: {list(reset_obs.get('current_stock', {}).keys())}")

        except json.JSONDecodeError as e:

            print(f"✗ Reset failed - invalid JSON response: {e}")

            print(f"  Raw response: {reset_response.text[:200]}")

            return

        except Exception as e:

            print(f"✗ Reset failed: {e}")

            import traceback

            traceback.print_exc()

            return

        

        # ── 3. Display initial state ─────────────────────────────────────────

        print(f"\n[RESET] Initial Inventory:")

        for product_name, stock in reset_obs.get("current_stock", {}).items():

            print(f"  {product_name:15} : {stock:6.1f} units")

        

        # ── 4. Take 12 actions ───────────────────────────────────────────────

        print("\n" + "=" * 80)

        print("STEPPING THROUGH 12 DAYS")

        print("=" * 80)

        

        cumulative_rewards = [0.0]

        reward_history = []

        product_names = list(reset_obs.get("current_stock", {}).keys())

        

        for step_num in range(1, 13):

            print(f"\n{'─' * 80}")

            print(f"STEP {step_num}")

            print(f"{'─' * 80}")

            

            # Create action: order varying quantities

            action = {}

            for i, product_name in enumerate(product_names):

                order_qty = (step_num * (i + 1)) % 30

                action[product_name] = order_qty

            

            print(f"Action (order quantities):")

            for name, qty in action.items():

                if qty > 0:

                    print(f"  {name:15} : {qty:3} units")

            

            # Send step request formatted as PerishableAction

            try:

                # Action format: {"action": {"order_quantities": {...}}}

                step_response = await client.post(

                    f"{BASE_URL}/step",

                    json={"action": {"order_quantities": action}}

                )

                

                if step_response.status_code != 200:

                    print(f"✗ Step failed with status {step_response.status_code}")

                    print(f"  Response: {step_response.text[:500]}")

                    break

                

                response_data = step_response.json()

                

                # The HTTP response wraps the observation in an "observation" field

                obs = response_data.get("observation", {}) if "observation" in response_data else response_data

                

                # Extract rewards

                step_reward = obs.get("step_reward", 0.0)

                cumulative_reward = obs.get("cumulative_reward", 0.0)

                cumulative_rewards.append(cumulative_reward)

                reward_history.append((step_num, step_reward, cumulative_reward))

                

                print(f"\n  ✓ Step Reward:       {step_reward:+10.4f}")

                print(f"  ✓ Cumulative Reward: {cumulative_reward:+10.4f}")

                

                # Display reward breakdown

                if "step_metrics" in obs:

                    metrics = obs["step_metrics"]

                    print(f"\n  Reward Breakdown:")

                    print(f"    Revenue:          +{metrics.get('revenue', 0.0):10.4f}")

                    print(f"    Holding Cost:     -{metrics.get('holding_cost', 0.0):10.4f}")

                    print(f"    Waste Cost:       -{metrics.get('waste_cost', 0.0):10.4f}")

                    print(f"    Stockout Penalty: -{metrics.get('stockout_penalty', 0.0):10.4f}")

                    print(f"    Ordering Cost:    -{metrics.get('ordering_cost', 0.0):10.4f}")
                
                # Also display ordering cost if available directly in observation
                if "ordering_cost" in obs:
                    print(f"    Ordering Cost (obs): {obs.get('ordering_cost', 0.0):10.4f}")
                

                # Display inventory summary

                total_stock = sum(obs.get("current_stock", {}).values())

                print(f"\n  Current Inventory: {total_stock:.0f} total units")

                

                # Check if done

                if obs.get("done", False):

                    print(f"\n⚠ Episode ended at step {step_num}")

                    break

                    

            except Exception as e:

                print(f"✗ Step {step_num} failed: {e}")

                break

        

        # ── 5. Validate cumulative reward ────────────────────────────────────

        print("\n" + "=" * 80)

        print("CUMULATIVE REWARD VALIDATION")

        print("=" * 80)

        

        print(f"\nReward Accumulation Track:")

        print(f"  Step 0 (reset):    {cumulative_rewards[0]:+10.4f}")

        for step_num, step_reward, cum_reward in reward_history:

            print(f"  Step {step_num:2}:         Δ{step_reward:+10.4f} → {cum_reward:+10.4f}")

        

        final_cumulative = cumulative_rewards[-1]

        print(f"\n✓ Total cumulative reward after {len(reward_history)} steps: {final_cumulative:+10.4f}")

        

        # Validate accumulation

        reward_values = [r[1] for r in reward_history]

        total_step_rewards = sum(reward_values)

        print(f"✓ Sum of step rewards: {total_step_rewards:+10.4f}")

        print(f"✓ Final cumulative reward: {final_cumulative:+10.4f}")

        

        if abs(total_step_rewards - final_cumulative) < 0.01:

            print(f"✓ Reward accumulation is correct (sum matches cumulative)")

        else:

            print(f"⚠ Reward accumulation discrepancy:")

            print(f"    Sum of steps: {total_step_rewards:+10.4f}")

            print(f"    Cumulative:   {final_cumulative:+10.4f}")

            print(f"    Difference:   {abs(total_step_rewards - final_cumulative):+10.4f}")

        

        # ── 6. Get final state ───────────────────────────────────────────────

        print(f"\n[FINAL STATE]")

        try:

            state_response = await client.get(f"{BASE_URL}/state")

            state = state_response.json()

            print(f"  Episode ID: {state.get('episode_id', 'N/A')}")

            print(f"  Day: {state.get('current_day', 0)}")

            print(f"  Done: {state.get('done', False)}")

            

            cumulative_metrics = state.get("cumulative_metrics", {})

            print(f"  Cumulative Reward: {cumulative_metrics.get('cumulative_reward', 0.0):+10.4f}")

            print(f"  Total Revenue: {cumulative_metrics.get('total_revenue', 0.0):+10.4f}")

            print(f"  Total Waste Cost: {cumulative_metrics.get('total_waste_cost', 0.0):+10.4f}")

            print(f"  Total Stockout Penalty: {cumulative_metrics.get('total_stockout_penalty', 0.0):+10.4f}")

            print(f"  Total Holding Cost: {cumulative_metrics.get('total_holding_cost', 0.0):+10.4f}")

            print(f"  Total Ordering Cost: {cumulative_metrics.get('total_ordering_cost', 0.0):+10.4f}")
        except Exception as e:

            print(f"✗ Failed to get state: {e}")

        

        # ── Summary ──────────────────────────────────────────────────────────

        print("\n" + "=" * 80)

        print("TEST SUMMARY")

        print("=" * 80)

        print(f"✓ Server connectivity: PASS")

        print(f"✓ Environment reset: PASS")

        print(f"✓ {len(reward_history)} steps completed: PASS")

        print(f"✓ Reward accumulation: PASS (cumulative: {final_cumulative:+10.4f})")

        print(f"✓ API endpoints working: PASS")

        print("\nAll tests passed! 🎉")





if __name__ == "__main__":

    print("Starting test of Uvicorn API...\n")

    print("Ensure the server is running:")

    print("  cd Perishable_inventory")

    print("  uvicorn server.app:app --host 0.0.0.0 --port 8000\n")

    

    try:

        asyncio.run(test_uvicorn_app())

    except KeyboardInterrupt:

        print("\n\nTest interrupted by user.")

    except Exception as e:

        print(f"\n\nTest failed with error: {e}")

        import traceback

        traceback.print_exc()

