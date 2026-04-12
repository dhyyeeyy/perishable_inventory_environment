from openenv.core.grading import BaseGrader
from typing import Dict, Any

class EasyGrader(BaseGrader):
    def grade(self, state: Dict[str, Any]) -> Dict[str, Any]:
        thresholds = state.get("thresholds", {})
        performance = state.get("performance", {})
        cumulative = state.get("cumulative_metrics", {})
        
        service_levels = performance.get("service_levels", {})
        waste_rates = performance.get("waste_rates", {})
        
        avg_service = sum(service_levels.values()) / len(service_levels) if service_levels else 0
        avg_waste = sum(waste_rates.values()) / len(waste_rates) if waste_rates else 0
        cumulative_reward = cumulative.get("cumulative_reward", 0)
        
        passed = (
            avg_service >= thresholds.get("min_service_level", 0.85) and
            avg_waste <= thresholds.get("max_waste_rate", 0.15) and
            cumulative_reward >= thresholds.get("min_cumulative_reward", 200.0)
        )
        
        return {
            "passed": passed,
            "score": cumulative_reward,
            "metrics": {
                "avg_service_level": avg_service,
                "avg_waste_rate": avg_waste,
                "cumulative_reward": cumulative_reward
            }
        }

class MediumGrader(BaseGrader):
    def grade(self, state: Dict[str, Any]) -> Dict[str, Any]:
        thresholds = state.get("thresholds", {})
        performance = state.get("performance", {})
        cumulative = state.get("cumulative_metrics", {})
        
        service_levels = performance.get("service_levels", {})
        waste_rates = performance.get("waste_rates", {})
        
        avg_service = sum(service_levels.values()) / len(service_levels) if service_levels else 0
        avg_waste = sum(waste_rates.values()) / len(waste_rates) if waste_rates else 0
        cumulative_reward = cumulative.get("cumulative_reward", 0)
        
        passed = (
            avg_service >= thresholds.get("min_service_level", 0.80) and
            avg_waste <= thresholds.get("max_waste_rate", 0.20) and
            cumulative_reward >= thresholds.get("min_cumulative_reward", 1000.0)
        )
        
        return {
            "passed": passed,
            "score": cumulative_reward,
            "metrics": {
                "avg_service_level": avg_service,
                "avg_waste_rate": avg_waste,
                "cumulative_reward": cumulative_reward
            }
        }

class HardGrader(BaseGrader):
    def grade(self, state: Dict[str, Any]) -> Dict[str, Any]:
        thresholds = state.get("thresholds", {})
        performance = state.get("performance", {})
        cumulative = state.get("cumulative_metrics", {})
        
        service_levels = performance.get("service_levels", {})
        waste_rates = performance.get("waste_rates", {})
        
        avg_service = sum(service_levels.values()) / len(service_levels) if service_levels else 0
        avg_waste = sum(waste_rates.values()) / len(waste_rates) if waste_rates else 0
        cumulative_reward = cumulative.get("cumulative_reward", 0)
        
        passed = (
            avg_service >= thresholds.get("min_service_level", 0.75) and
            avg_waste <= thresholds.get("max_waste_rate", 0.25) and
            cumulative_reward >= thresholds.get("min_cumulative_reward", 2000.0)
        )
        
        return {
            "passed": passed,
            "score": cumulative_reward,
            "metrics": {
                "avg_service_level": avg_service,
                "avg_waste_rate": avg_waste,
                "cumulative_reward": cumulative_reward
            }
        }
