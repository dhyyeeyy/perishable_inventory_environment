#!/usr/bin/env python
"""Direct test of the environment without HTTP."""

import sys
sys.path.insert(0, r"d:\Scaler_hackathon\perishable_inventory_environment\Perishable_inventory")

from server.test_env_environment import PerishableInventoryEnvironment
from models import PerishableAction

print("=" * 60)
print("DIRECT ENVIRONMENT TEST (NO HTTP)")
print("=" * 60)

try:
    print("\n1. Creating environment...")
    env = PerishableInventoryEnvironment()
    print(f"   [OK] Environment created")
    print(f"   Task: {env.task_name}")
    print(f"   Products: {len(env.product_names)} products")
    print(f"   Products: {env.product_names}")
    
    print("\n2. Calling reset()...")
    obs_dict = env.reset()
    print(f"   [OK] Reset successful")
    print(f"   Episode days: {obs_dict.get('episode_days')}")
    print(f"   Current day: {obs_dict.get('current_day')}")
    print(f"   Products in obs: {list(obs_dict.get('current_stock', {}).keys())}")
    print(f"   Stock: {obs_dict.get('current_stock', {})}")
    
    print("\n3. Creating PerishableAction...")
    action_dict = {"tomatoes": 10, "onions": 5}
    action = PerishableAction(order_quantities=action_dict)
    print(f"   [OK] Action created: {action}")
    
    print("\n4. Calling step(action_dict)...")
    obs_step = env.step(action_dict)
    print(f"   [OK] Step successful")
    print(f"   Step reward: {obs_step.get('step_reward')}")
    print(f"   Cumulative reward: {obs_step.get('cumulative_reward')}")
    
    print("\n5. Getting state...")
    state = env.state
    print(f"   [OK] State retrieved")
    print(f"   Episode ID: {state.get('episode_id')}")
    print(f"   Current day: {state.get('current_day')}")
    
    print("\n" + "=" * 60)
    print("[OK] ALL TESTS PASSED")
    print("=" * 60)
    
except Exception as e:
    print(f"\n[ERROR] Exception: {e}")
    import traceback
    traceback.print_exc()
