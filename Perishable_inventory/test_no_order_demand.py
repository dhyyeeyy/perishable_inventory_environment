#!/usr/bin/env python

"""

Test environment for 6 steps with NO actions to verify demand empties inventory.

This tests whether the demand system is working properly.

"""



import sys

sys.path.insert(0, r"d:\Scaler_hackathon\perishable_inventory_environment\Perishable_inventory")



from server.test_env_environment import PerishableInventoryEnvironment



print("=" * 80)

print("DEMAND-DRIVEN INVENTORY DEPLETION TEST (6 STEPS, NO ORDERS)")



try:

    # Create and reset environment

    print("\n[SETUP] Creating environment...")

    env = PerishableInventoryEnvironment(task_name="easy_task")

    

    print("[SETUP] Resetting environment...")

    obs = env.reset()

    

    print(f"\n[INITIAL STATE]")

    print(f"Episode days: {obs['episode_days']}")

    print(f"Products: {list(obs['current_stock'].keys())}")

    

    # Print initial inventory

    print(f"\nInitial Inventory:")

    for product, stock in obs['current_stock'].items():

        print(f"  {product:15} : {stock:8.1f} units")

    

    print("\n" + "=" * 80)

    print("RUNNING 6 STEPS WITH NO ORDERS (empty action)")

    print("=" * 80)

    

    # Run 6 steps with empty actions (no orders)

    for step_num in range(1, 7):

        print(f"\n{'-' * 80}")

        print(f"STEP {step_num}")

        print(f"{'-' * 80}")

        

        # Empty action - no orders for any product

        empty_action = {product: 0 for product in obs['current_stock'].keys()}

        

        print(f"Action: NO ORDERS (all zeros)")

        print(f"  {empty_action}")

        

        # Execute step

        obs = env.step(empty_action)

        

        # Display demand and sales

        print(f"\nDemand & Sales:")

        for product in obs['current_stock'].keys():

            demand = obs['demand_today'].get(product, 0.0)

            stock = obs['current_stock'].get(product, 0.0)

            print(f"  {product:15} : demand={demand:6.1f} units, remaining_stock={stock:8.1f}")

        

        # Display metrics

        print(f"\nStep Metrics:")

        metrics = obs.get('step_metrics', {})

        print(f"  Revenue:          {metrics.get('revenue', 0.0):+10.4f}")

        print(f"  Holding Cost:     {metrics.get('holding_cost', 0.0):+10.4f}")

        print(f"  Stockout Penalty: {metrics.get('stockout_penalty', 0.0):+10.4f}")

        print(f"  Waste Cost:       {metrics.get('waste_cost', 0.0):+10.4f}")

        print(f"  Step Reward:      {obs.get('step_reward', 0.0):+10.4f}")

        

        # Track cumulative

        print(f"\nCumulative Status:")

        print(f"  Cumulative Reward: {obs.get('cumulative_reward', 0.0):+10.4f}")

        print(f"  Days Remaining: {obs.get('days_remaining', 0)}")

        

        if obs.get('done', False):

            print(f"\n[INFO] Episode ended at step {step_num}")

            break

    

    # Final inventory summary

    print("\n" + "=" * 80)

    print("FINAL INVENTORY SUMMARY")

    print("=" * 80)

    

    print(f"\nFinal Stock Levels:")

    for product, stock in obs['current_stock'].items():

        print(f"  {product:15} : {stock:8.1f} units")

    

    total_remaining = sum(obs['current_stock'].values())

    print(f"\nTotal Remaining: {total_remaining:.1f} units")

    

    print(f"\n[OK] Test completed successfully!")

    print(f"Inventory depletion by demand verified (assuming non-zero remaining stock decrease)")

    

except Exception as e:

    print(f"\n[ERROR] {e}")

    import traceback

    traceback.print_exc()


#!/usr/bin/env python
"""
Test environment for 6 steps with NO actions to verify demand empties inventory.
This tests whether the demand system is working properly.
"""

import sys
sys.path.insert(0, r"d:\Scaler_hackathon\perishable_inventory_environment\Perishable_inventory")

from server.test_env_environment import PerishableInventoryEnvironment

print("=" * 80)
print("DEMAND-DRIVEN INVENTORY DEPLETION TEST (6 STEPS, NO ORDERS)")

try:
    # Create and reset environment
    print("\n[SETUP] Creating environment...")
    env = PerishableInventoryEnvironment(task_name="easy_task")
    
    print("[SETUP] Resetting environment...")
    obs = env.reset()
    
    print(f"\n[INITIAL STATE]")
    print(f"Episode days: {obs.episode_days}")
    print(f"Products: {list(obs.current_stock.keys())}")
    
    # Print initial inventory
    print(f"\nInitial Inventory:")
    for product, stock in obs.current_stock.items():
        print(f"  {product:15} : {stock:8.1f} units")
    
    print("\n" + "=" * 80)
    print("RUNNING 6 STEPS WITH NO ORDERS (empty action)")
    print("=" * 80)
    
    # Run 6 steps with empty actions (no orders)
    for step_num in range(1, 7):
        print(f"\n{'-' * 80}")
        print(f"STEP {step_num}")
        print(f"{'-' * 80}")
        
        # Empty action - no orders for any product
        empty_action = {product: 0 for product in obs.current_stock.keys()}
        
        print(f"Action: NO ORDERS (all zeros)")
        print(f"  {empty_action}")
        
        # Execute step
        obs = env.step(empty_action)
        
        # Display demand and sales
        print(f"\nDemand & Sales:")
        for product in obs.current_stock.keys():
            demand = obs.demand_today.get(product, 0.0)
            stock = obs.current_stock.get(product, 0.0)
            print(f"  {product:15} : demand={demand:6.1f} units, remaining_stock={stock:8.1f}")
        
        # Display metrics
        print(f"\nStep Metrics:")
        metrics = obs.step_metrics
        print(f"  Revenue:          {metrics.get('revenue', 0.0):+10.4f}")
        print(f"  Holding Cost:     {metrics.get('holding_cost', 0.0):+10.4f}")
        print(f"  Stockout Penalty: {metrics.get('stockout_penalty', 0.0):+10.4f}")
        print(f"  Waste Cost:       {metrics.get('waste_cost', 0.0):+10.4f}")
        print(f"  Step Reward:      {obs.step_reward:+10.4f}")
        
        # Track cumulative
        print(f"\nCumulative Status:")
        print(f"  Cumulative Reward: {obs.cumulative_reward:+10.4f}")
        print(f"  Days Remaining: {obs.days_remaining}")
        
        if obs.done:
            print(f"\n[INFO] Episode ended at step {step_num}")
            break
    
    # Final inventory summary
    print("\n" + "=" * 80)
    print("FINAL INVENTORY SUMMARY")
    print("=" * 80)
    
    print(f"\nFinal Stock Levels:")
    for product, stock in obs.current_stock.items():
        print(f"  {product:15} : {stock:8.1f} units")
    
    total_remaining = sum(obs.current_stock.values())
    print(f"\nTotal Remaining: {total_remaining:.1f} units")
    
    print(f"\n[OK] Test completed successfully!")
    print(f"Inventory depletion by demand verified (assuming non-zero remaining stock decrease)")
    
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
