---
title: Perishable Inventory Management Environment
emoji: 1
colorFrom: green
colorTo: orange
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - reinforcement-learning
  - inventory-management
  - supply-chain
---

# Perishable Inventory Management Environment

A reinforcement learning environment for managing perishable inventory in retail settings, built with OpenEnv framework.

## Overview

This environment simulates the challenges of managing perishable goods inventory, where agents must balance competing objectives:
- **Maximize revenue** by meeting customer demand
- **Minimize stockouts** (lost sales with high penalties)
- **Minimize waste** (expired inventory with full cost loss)
- **Minimize holding costs** (storage costs that increase with age)
- **Optimize ordering costs** (transaction costs for placing orders)

## Features

### Core Simulation
- **Multi-product inventory management** with different shelf lives and demand patterns
- **Perishable goods** with expiration tracking and FIFO rotation
- **Demand forecasting** with 3-day look-ahead predictions
- **Supply chain delays** with configurable delivery windows
- **Festival effects** and seasonal demand variations
- **Real-time metrics** tracking revenue, costs, and service levels

### Task Difficulty Levels
- **Easy Task**: Stable demand, longer shelf lives, generous margins
- **Medium Task**: Variable demand, moderate shelf lives, tighter margins  
- **Hard Task**: High demand volatility, short shelf lives, thin margins

### Evaluation Metrics
- **Service Level**: Percentage of demand satisfied (target >85%)
- **Waste Rate**: Percentage of inventory expired (target <15%)
- **Cumulative Reward**: Total profit after all costs and penalties

## Quick Start

### Prerequisites
- Python 3.8+
- Docker (for containerized deployment)
- OpenAI-compatible API access

### Setup

1. **Clone the repository**:
```bash
git clone https://github.com/dhyyeeyy/perishable_inventory_environment.git
cd perishable_inventory_environment
```

2. **Install dependencies**:
```bash
cd Perishable_inventory
pip install -e .
```

3. **Set up environment variables**:
```bash
# Required for LLM inference
export HF_TOKEN="your-huggingface-token"
export API_KEY="your-openai-api-key"
export API_BASE_URL="https://openrouter.ai/api/v1"
export MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"

# Required for task specification
export PERISHABLE_INVENTORY_TASK="easy_task"  # or "medium_task", "hard_task"

# Optional for Docker deployment
export IMAGE_NAME="perishable-inventory-env:latest"
```

## Usage

### Running the Environment Server

1. **Start the FastAPI server**:
```bash
cd Perishable_inventory/server
uvicorn app:app --host 0.0.0.0 --port 8000
```

2. **Or run with Docker**:
```bash
docker build -t perishable-inventory-env:latest -f server/Dockerfile .
docker run -p 8000:8000 perishable-inventory-env:latest
```

### Running Inference

1. **With LLM agent**:
```bash
cd perishable_inventory_environment
python inference.py
```

2. **With heuristic testing**:
```bash
python test_grading.py
```

### Environment Variables for Inference

| Variable | Required | Default | Description |
|----------|-----------|---------|-------------|
| `HF_TOKEN` | Yes | - | Hugging Face API token |
| `API_KEY` | Yes | - | OpenAI/OpenRouter API key |
| `API_BASE_URL` | No | `https://openrouter.ai/api/v1` | API base URL |
| `MODEL_NAME` | No | `meta-llama/Llama-3.3-70B-Instruct` | LLM model name |
| `PERISHABLE_INVENTORY_TASK` | Yes | - | Task difficulty (`easy_task`, `medium_task`, `hard_task`) |
| `IMAGE_NAME` | No | - | Docker image name (for containerized deployment) |

## Project Structure

```
perishable_inventory_environment/
|-- inference.py              # LLM agent implementation
|--Perishable_inventory/
    |-- server/
    |   |-- app.py                 # FastAPI server implementation
    |   |-- test_env_environment.py # Core environment logic
    |   |-- grader/
    |   |   |-- config_taks.json  # Task configurations
    |   |   `-- graders.py     # Evaluation logic
    |   `-- Dockerfile             # Container configuration
    |-- client.py                 # HTTP client for environment interaction
    |-- models.py                 # Data models (PerishableAction, PerishableObservation)
    |-- openenv.yaml              # OpenEnv configuration
    |-- pyproject.toml            # Package configuration
    `-- requirements.txt           # Python dependencies



## API Reference

### Environment Actions

**PerishableAction**: Dictionary mapping product names to order quantities
```python
action = {
    "tomatoes": 25,
    "onions": 15,
    "milk_pouch": 30
}
```

### Environment Observations

**PerishableObservation**: Complete state information
```python
observation = {
    "current_stock": {"tomatoes": 45.2, "onions": 23.1},
    "avg_age": {"tomatoes": 1.2, "onions": 0.8},
    "days_until_expiry": {"tomatoes": 3, "onions": 5},
    "pending_deliveries": {"qty": {"tomatoes": 20}, "eta_days": {"tomatoes": 2}},
    "demand_today": {"tomatoes": 12.5, "onions": 8.3},
    "demand_forecast": {"tomatoes": [10.2, 11.5, 12.8], "onions": [7.1, 8.2, 9.0]},
    "current_day": 15,
    "episode_days": 30,
    "days_remaining": 15,
    "done": False,
    "step_reward": 245.67,
    "cumulative_reward": 3256.78,
    "step_metrics": {
        "revenue": 856.32,
        "stockout_penalty": 0.0,
        "waste_cost": 45.23,
        "holding_cost": 67.89,
        "ordering_cost": 12.50
    }
}
```

### Reward Calculation

```python
reward = revenue 
         - stockout_penalty    # Highest cost: lost margin on missed sales
         - waste_cost         # Full buy price for expired units
         - holding_cost       # Increases with inventory age
         - ordering_cost       # 15% of purchase price per unit ordered
```

## Examples

### Basic Agent Example

```python
import asyncio
from Perishable_inventory.client import TestEnv
from Perishable_inventory.models import PerishableAction

async def simple_agent():
    env = TestEnv("http://localhost:8000")
    
    # Reset environment
    result = await env.reset(task_name="easy_task")
    obs = result.observation
    
    # Run episode
    for day in range(obs.episode_days):
        # Simple heuristic: order if stock < 2 days demand
        orders = {}
        for product, stock in obs.current_stock.items():
            avg_demand = sum(obs.demand_forecast[product]) / 3
            if stock < avg_demand * 2:
                orders[product] = int(avg_demand * 3)
            else:
                orders[product] = 0
        
        action = PerishableAction(order_quantities=orders)
        result = await env.step(action)
        obs = result.observation
        
        print(f"Day {day}: Reward {obs.step_reward:.2f}")

if __name__ == "__main__":
    asyncio.run(simple_agent())
```

### LLM Agent Integration

```python
# Set environment variables
os.environ["PERISHABLE_INVENTORY_TASK"] = "medium_task"
os.environ["API_KEY"] = "your-api-key"

# Run inference
python inference.py
```

## Configuration

### Task Configuration

Tasks are configured in `server/grader/config_taks.json`:

```json
{
  "easy_task": {
    "episode_days": 30,
    "products": [...],
    "demand": {"noise": 0.1},
    "reward_weights": {
      "stockout_multiplier": 2.0,
      "waste_multiplier": 1.0,
      "holding_cost_per_day": 0.01
    },
    "grading": {
      "min_service_level": 0.85,
      "max_waste_rate": 0.15,
      "min_cumulative_reward": 200.0
    }
  }
}
```

### Product Configuration

Each product has configurable properties:
- `buy_price`: Purchase cost per unit
- `sell_price`: Selling price per unit  
- `shelf_life`: Days before expiration
- `initial_inventory`: Starting stock level
- `max_order`: Maximum order quantity per day

## Development

### Adding New Products

1. Update product configuration in `config_taks.json`
2. Adjust demand parameters and shelf lives
3. Test with different difficulty levels

### Modifying Difficulty

1. Adjust `demand_noise` for volatility
2. Modify `shelf_life` for perishability
3. Tune `reward_weights` for cost emphasis
4. Update grading thresholds accordingly

### Testing

```bash
# Test server functionality
python test_uvicorn_app.py

# Test grading system
python test_grading.py

# Test with different tasks
PERISHABLE_INVENTORY_TASK="hard_task" python inference.py
```

## Performance Optimization

### Environment Tuning
- **Delivery windows**: Adjust `delivery_days_range` for supply chain realism
- **Demand patterns**: Configure `festival_days` for seasonal effects
- **Cost parameters**: Fine-tune multipliers for business impact

### Agent Optimization
- **Prompt engineering**: System prompts in `inference.py` for LLM guidance
- **Temperature settings**: Lower values (0.1) for consistent behavior
- **History tracking**: Use 7-day patterns for trend recognition

## Troubleshooting

### Common Issues

1. **Connection errors**: Ensure server is running on port 8000
2. **API failures**: Check environment variables and API keys
3. **Docker build failures**: Verify build context and dependencies
4. **Poor performance**: Adjust temperature and prompt engineering

### Debug Mode

Enable debug output by setting environment variables:
```bash
export DEBUG=1
python inference.py
```

## Deploying to Hugging Face Spaces

You can easily deploy your OpenEnv environment to Hugging Face Spaces using the `openenv push` command:

```bash
# From the environment directory (where openenv.yaml is located)
openenv push

# Or specify options
openenv push --namespace my-org --private
```

The `openenv push` command will:
1. Validate that the directory is an OpenEnv environment (checks for `openenv.yaml`)
2. Prepare a custom build for Hugging Face Docker space (enables web interface)
3. Upload to Hugging Face (ensuring you're logged in)

### Prerequisites

- Authenticate with Hugging Face: The command will prompt for login if not already authenticated

### Options

- `--directory`, `-d`: Directory containing the OpenEnv environment (defaults to current directory)
- `--repo-id`, `-r`: Repository ID in format 'username/repo-name' (defaults to 'username/env-name' from openenv.yaml)
- `--base-image`, `-b`: Base Docker image to use (overrides Dockerfile FROM)
- `--private`: Deploy the space as private (default: public)

After deployment, your space will be available at:
`https://huggingface.co/spaces/<repo-id>`

The deployed space includes:
- **Web Interface** at `/web` - Interactive UI for exploring the environment
- **API Documentation** at `/docs` - Full OpenAPI/Swagger interface
- **Health Check** at `/health` - Container health monitoring
- **WebSocket** at `/ws` - Persistent session endpoint for low-latency interactions

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Ensure all existing tests pass
5. Submit pull request with clear description

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Acknowledgments

Built with OpenEnv framework for reinforcement learning environments.