
import numpy as np
from enum import Enum
from .geometry import ComplementaryMetrics

class TaskType(Enum):
    CONTINUAL = "continual"
    STRUCTURED = "structured"

class Scenario(Enum):
    NATURAL_LANGUAGE = "natural_language"
    GRID_WORLD = "grid_world"
    GRID_WORLD_LATENT = "grid_world_latent"
    FEW_SHOT = "few_shot"

def _generate_trajectory_points(
    context_length: int,
    hidden_dim: int,
    layer_curvatures: dict
) -> np.ndarray:
    """
    Generate synthetic trajectory points that exhibit the specified curvature profile.
    This is a simplified simulation for visualization purposes.
    """
    # Create a smoothing random walk
    trajectory = np.zeros((context_length, hidden_dim))
    
    # We use valid deep layer curvature as a proxy for how "straight" to make the path
    # Lower curvature = straighter
    target_curvature = layer_curvatures.get(25, 0.5) 
    
    # Noise level acts inversely to straightness
    noise_level = target_curvature * 0.5
    
    # Generate a straight line direction
    direction = np.random.randn(hidden_dim)
    direction /= np.linalg.norm(direction)
    
    current_point = np.zeros(hidden_dim)
    trajectory[0] = current_point
    
    for t in range(1, context_length):
        # Move in general direction + noise
        step = direction + np.random.randn(hidden_dim) * noise_level
        step /= np.linalg.norm(step)
        
        current_point += step
        trajectory[t] = current_point
        
    return trajectory

def simulate_trajectory_continual(
    context_length: int,
    hidden_dim: int = 64,
    num_layers: int = 26,
    scenario: Scenario = Scenario.NATURAL_LANGUAGE
) -> dict:
    """
    Simulate neural trajectories for continual prediction tasks.
    """
    np.random.seed(42)  # Reproducibility
    
    max_context = 2048 if scenario == Scenario.GRID_WORLD_LATENT else 1024
    
    # Base curvature decreases with context length (paper finding)
    context_factor = 1.0 - 0.7 * (context_length - 64) / (max_context - 64)
    
    layer_curvatures = {}
    
    for layer in range(1, num_layers + 1):
        if layer <= 25:
            layer_factor = 1.0 - 0.6 * (layer - 1) / (25 - 1)
        else:
            layer_factor = 0.4 + 0.2 * (layer - 25) / (num_layers - 25)
        
        base_curvature = 0.9
        curvature = base_curvature * layer_factor * context_factor
        
        curvature += np.random.normal(0, 0.02)
        curvature = max(0.1, min(1.2, curvature))
        
        layer_curvatures[layer] = curvature
    
    trajectory = _generate_trajectory_points(
        context_length, hidden_dim, layer_curvatures
    )
    
    complementary = None
    if scenario in [Scenario.GRID_WORLD, Scenario.GRID_WORLD_LATENT]:
        context_norm = (context_length - 64) / (max_context - 64)
        complementary = ComplementaryMetrics(
            menger_straightening=0.1 + 0.2 * context_norm,
            effective_dimensionality=6.0 - 3.0 * context_norm,
            elongation=0.3 + 0.4 * context_norm
        )
    
    return {
        "layer_curvatures": layer_curvatures,
        "trajectory": trajectory,
        "context_length": context_length,
        "scenario": scenario.value,
        "complementary_metrics": complementary
    }

def simulate_trajectory_structured(
    num_shots: int,
    phase: str = "all"
) -> dict:
    """
    Simulate neural trajectories for structured prediction (few-shot) tasks.
    """
    phase_straightening = {
        "question": {
            0: 0.45,
            1: 0.14,
            2: 0.12,
            3: 0.11,
            4: 0.10,
            5: 0.10,
            6: 0.09,
            7: 0.09,
            8: 0.09
        },
        "transition": {
            0: 0.10,
            1: 0.15,
            2: 0.22,
            3: 0.28,
            4: 0.33,
            5: 0.38,
            6: 0.42,
            7: 0.45,
            8: 0.48
        },
        "answer": {
            0: 0.20,
            1: 0.21,
            2: 0.19,
            3: 0.20,
            4: 0.21,
            5: 0.20,
            6: 0.19,
            7: 0.20,
            8: 0.21
        }
    }
    
    if phase == "all":
        result = {}
        for p in ["question", "transition", "answer"]:
            result[p] = {
                shot: phase_straightening[p].get(shot, phase_straightening[p][8])
                for shot in range(num_shots + 1)
            }
        return result
    else:
        return {
            phase: {
                shot: phase_straightening[phase].get(shot, phase_straightening[phase][8])
                for shot in range(num_shots + 1)
            }
        }
