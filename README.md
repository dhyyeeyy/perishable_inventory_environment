# Perishable Inventory Management Environment

A sophisticated reinforcement learning environment for managing perishable inventory in retail settings, built with OpenEnv framework. This project simulates the complex challenges of inventory management where agents must balance competing objectives of maximizing revenue while minimizing waste, stockouts, and costs.

## 🎯 Project Overview

This environment addresses real-world supply chain challenges faced by retailers managing perishable goods:

- **Multi-product inventory management** with different shelf lives and demand patterns
- **Perishable goods simulation** with expiration tracking and FIFO rotation  
- **Demand forecasting** with 3-day look-ahead predictions
- **Supply chain delays** with configurable delivery windows
- **Cost optimization** balancing ordering, holding, waste, and stockout costs
- **Performance evaluation** with service levels and waste rate metrics

## 🏗️ Architecture

```
perishable_inventory_environment/
├── Perishable_inventory/           # Core environment package
│   ├── server/                    # FastAPI server implementation
│   │   ├── app.py                # Main FastAPI application
│   │   ├── test_env_environment.py # Core environment logic
│   │   ├── grader/              # Evaluation and scoring
│   │   │   ├── config_taks.json  # Task configurations
│   │   │   └── graders.py     # Grading logic
│   │   └── Dockerfile          # Container configuration
│   ├── client.py                # HTTP client for environment interaction
│   ├── models.py                # Data models (Action, Observation)
│   ├── openenv.yaml             # OpenEnv manifest
│   ├── pyproject.toml           # Package configuration
│   ├── requirements.txt          # Dependencies
│   └── README.md               # Environment-specific documentation
├── inference.py                 # LLM agent implementation
└── README.md                  # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Docker (for containerized deployment)
- OpenAI-compatible API access (for LLM agent)

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/dhyyeeyy/perishable_inventory_environment.git
cd perishable_inventory_environment
```

2. **Set up the environment**:
```bash
cd Perishable_inventory
pip install -e .
```

3. **Configure environment variables**:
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

### Running the System

1. **Start the environment server**:
```bash
cd Perishable_inventory/server
uvicorn app:app --host 0.0.0.0 --port 8000
```

2. **Run the LLM agent**:
```bash
cd perishable_inventory_environment
python inference.py
```

3. **Test with heuristics**:
```bash
python test_grading.py
```

## 🎮 Environment Features

### Task Difficulty Levels

- **Easy Task**: Stable demand, longer shelf lives, generous margins
- **Medium Task**: Variable demand, moderate shelf lives, tighter margins
- **Hard Task**: High demand volatility, short shelf lives, thin margins

### Core Mechanics

- **Perishable Goods**: Items have limited shelf life and expire
- **Demand Forecasting**: 3-day look-ahead predictions available
- **Supply Chain Delays**: Configurable delivery windows (2-4 days)
- **Cost Structure**: Multiple cost components affecting profitability
- **Performance Metrics**: Service level, waste rate, cumulative reward

### Reward System

```python
reward = revenue 
         - stockout_penalty    # Lost margin on missed sales
         - waste_cost         # Full buy price for expired units
         - holding_cost       # Storage costs increasing with age
         - ordering_cost       # 15% of purchase price per unit ordered
```

## 📊 Performance Evaluation

### Key Metrics
- **Service Level**: Percentage of demand satisfied (target >85%)
- **Waste Rate**: Percentage of inventory expired (target <15%)
- **Cumulative Reward**: Total profit after all costs and penalties

### Grading System
Each task has specific thresholds for:
- Minimum service level requirements
- Maximum acceptable waste rates
- Minimum cumulative reward targets

## 🤖 AI Agent Integration

### LLM-Powered Decision Making
The system includes a sophisticated LLM agent that:
- Analyzes inventory state and demand forecasts
- Makes ordering decisions based on business rules
- Balances competing cost factors
- Learns from historical performance

### Prompt Engineering
Features carefully crafted system prompts with:
- Clear role definition and objectives
- Structured decision rules
- Domain-specific knowledge
- Consistency constraints
- Output format specifications

## 🐳 Docker Deployment

### Build and Run
```bash
# Build the Docker image
docker build -t perishable-inventory-env:latest -f Perishable_inventory/server/Dockerfile .

# Run the container
docker run -p 8000:8000 perishable-inventory-env:latest
```

### Environment Variables
All configuration is done through environment variables for containerized deployment:
- API keys and model settings
- Task difficulty selection
- Server configuration

## 🧪 Testing

### Unit Tests
```bash
# Test server functionality
python test_uvicorn_app.py

# Test grading system
python test_grading.py
```

### Integration Tests
```bash
# Test with different tasks
PERISHABLE_INVENTORY_TASK="easy_task" python inference.py
PERISHABLE_INVENTORY_TASK="medium_task" python inference.py
PERISHABLE_INVENTORY_TASK="hard_task" python inference.py
```

## 📈 Performance Optimization

### Environment Tuning
- **Delivery windows**: Adjust for supply chain realism
- **Demand patterns**: Configure seasonal effects
- **Cost parameters**: Fine-tune business impact multipliers

### Agent Optimization
- **Temperature settings**: Lower values (0.1) for consistent behavior
- **History tracking**: Use 7-day patterns for trend recognition
- **Prompt refinement**: Iterative improvement of decision logic

## 🔧 Configuration

### Task Configuration
Tasks are configured in `Perishable_inventory/server/grader/config_taks.json`:
- Episode duration
- Product properties (shelf life, prices, demand)
- Reward weights and multipliers
- Grading thresholds

### Product Properties
Each product has configurable:
- `buy_price`: Purchase cost per unit
- `sell_price`: Selling price per unit
- `shelf_life`: Days before expiration
- `initial_inventory`: Starting stock level
- `max_order`: Maximum order quantity per day

## 🌐 Deployment Options

### Local Development
- Direct server execution with uvicorn
- Hot reload support for development
- Debug mode with detailed logging

### Containerized Deployment
- Docker image with all dependencies
- Environment variable configuration
- Scalable deployment options

### Cloud Deployment
- Hugging Face Spaces integration
- OpenEnv framework support
- Automatic deployment with `openenv push`

## 🛠️ Development Workflow

### Adding New Products
1. Update product configuration in `config_taks.json`
2. Adjust demand parameters and shelf lives
3. Test with different difficulty levels
4. Update evaluation metrics if needed

### Modifying Difficulty
1. Adjust `demand_noise` for volatility
2. Modify `shelf_life` for perishability
3. Tune `reward_weights` for cost emphasis
4. Update grading thresholds accordingly

## 📚 Documentation

- **Environment Documentation**: `Perishable_inventory/README.md`
- **API Reference**: Detailed in environment README
- **Configuration Guide**: Task and product setup
- **Deployment Instructions**: Local, Docker, and cloud options

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add comprehensive tests for new functionality
4. Ensure all existing tests pass
5. Submit a pull request with clear description

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

Built with the OpenEnv framework for reinforcement learning environments. Inspired by real-world retail inventory management challenges.

## 📞 Support

For issues, questions, or contributions:
- Check the documentation in `Perishable_inventory/README.md`
- Review the configuration examples
- Test with different environment variables
- Use debug mode for troubleshooting

---

**Note**: This is a research and educational environment designed to explore reinforcement learning approaches to perishable inventory management. The simulation models realistic business constraints and provides a platform for developing and testing inventory optimization strategies.