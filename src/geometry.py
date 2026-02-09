
import numpy as np
from dataclasses import dataclass

@dataclass
class NeuralTrajectory:
    """Represents hidden states across a sequence at a specific layer."""
    hidden_states: np.ndarray  # Shape: (sequence_length, hidden_dim)
    layer: int
    
@dataclass
class StraighteningMetric:
    """Stores straightening computation results."""
    curvature_by_layer: dict  # {layer: mean_curvature}
    straightening_score: float  # κ̄_layer1 - κ̄_layerL
    layer_1_curvature: float
    deep_layer_curvature: float

@dataclass
class ComplementaryMetrics:
    """Stores complementary geometric measures from the paper."""
    menger_straightening: float  # Normalized Menger straightening (0=random, 2=collinear)
    effective_dimensionality: float  # Participation Ratio from PCA
    elongation: float  # 1 - λ₂/λ₁ (0=isotropic, 1=maximally elongated)


def compute_transition_vectors(hidden_states: np.ndarray) -> np.ndarray:
    """
    Compute transition vectors between consecutive hidden states.
    v_t = h_{t+1} - h_t
    """
    return np.diff(hidden_states, axis=0)


def compute_local_curvature(transitions: np.ndarray) -> np.ndarray:
    """
    Compute local curvature as angle between consecutive transition vectors.
    κ_t = arccos(v_t · v_{t+1} / (|v_t| |v_{t+1}|))
    """
    if len(transitions) < 2:
        return np.array([])
    
    curvatures = []
    for t in range(len(transitions) - 1):
        v_t = transitions[t]
        v_t1 = transitions[t + 1]
        
        # Compute norms
        norm_t = np.linalg.norm(v_t)
        norm_t1 = np.linalg.norm(v_t1)
        
        # Handle zero vectors
        if norm_t < 1e-10 or norm_t1 < 1e-10:
            curvatures.append(0.0)
            continue
        
        # Compute cosine similarity
        cos_angle = np.dot(v_t, v_t1) / (norm_t * norm_t1)
        
        # Clip to valid range for arccos
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        
        # Curvature is the angle
        curvature = np.arccos(cos_angle)
        curvatures.append(curvature)
    
    return np.array(curvatures)


def compute_mean_curvature(hidden_states: np.ndarray) -> float:
    """
    Compute mean curvature for a sequence of hidden states.
    """
    transitions = compute_transition_vectors(hidden_states)
    curvatures = compute_local_curvature(transitions)
    
    if len(curvatures) == 0:
        return 0.0
    
    return float(np.mean(curvatures))


def compute_straightening(
    layer_curvatures: dict,
    layer_1: int = 1,
    deep_layer: int = 25
) -> StraighteningMetric:
    """
    Compute straightening score as difference between early and deep layer curvature.
    S = κ̄_layer1 - κ̄_layerL
    """
    kappa_1 = layer_curvatures.get(layer_1, 0.0)
    kappa_deep = layer_curvatures.get(deep_layer, 0.0)
    
    straightening_score = kappa_1 - kappa_deep
    
    return StraighteningMetric(
        curvature_by_layer=layer_curvatures,
        straightening_score=straightening_score,
        layer_1_curvature=kappa_1,
        deep_layer_curvature=kappa_deep
    )


def compute_menger_curvature(transitions: np.ndarray) -> np.ndarray:
    """
    Compute Menger curvature for normalized transition vectors.
    κ = 4K / (abc) where K is triangle area
    """
    if len(transitions) < 2:
        return np.array([])
    
    # Normalize to unit length
    norms = np.linalg.norm(transitions, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    normalized = transitions / norms
    
    menger_curvatures = []
    for t in range(len(normalized) - 1):
        a, b = 1.0, 1.0
        c = np.linalg.norm(normalized[t] - normalized[t + 1])
        s = (a + b + c) / 2
        
        area_sq = s * (s - a) * (s - b) * (s - c)
        if area_sq <= 0:
            menger_curvatures.append(0.0)
            continue
        
        K = np.sqrt(area_sq)
        kappa = 4 * K / (a * b * c) if (a * b * c) > 1e-10 else 0.0
        menger_curvatures.append(kappa)
    
    return np.array(menger_curvatures)


def compute_effective_dimensionality(hidden_states: np.ndarray) -> float:
    """
    Compute effective dimensionality using Participation Ratio.
    (Σλ_i)² / Σλ_i²
    """
    centered = hidden_states - np.mean(hidden_states, axis=0)
    cov = np.cov(centered.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.maximum(eigenvalues, 0)
    
    sum_lambda = np.sum(eigenvalues)
    sum_lambda_sq = np.sum(eigenvalues ** 2)
    
    if sum_lambda_sq < 1e-10:
        return 1.0
    
    return (sum_lambda ** 2) / sum_lambda_sq


def compute_elongation(hidden_states: np.ndarray) -> float:
    """
    Compute elongation (anisotropy) of the trajectory.
    E_p = 1 - λ_2/λ_1
    """
    centered = hidden_states - np.mean(hidden_states, axis=0)
    cov = np.cov(centered.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]
    
    lambda_1 = eigenvalues[0] if len(eigenvalues) > 0 else 1.0
    lambda_2 = eigenvalues[1] if len(eigenvalues) > 1 else 0.0
    
    if lambda_1 < 1e-10:
        return 0.0
    
    return 1.0 - (lambda_2 / lambda_1)


def compute_complementary_metrics(hidden_states: np.ndarray) -> ComplementaryMetrics:
    """
    Compute all complementary geometric metrics from the paper.
    """
    transitions = compute_transition_vectors(hidden_states)
    menger_curv = compute_menger_curvature(transitions)
    
    return ComplementaryMetrics(
        menger_straightening=float(np.mean(menger_curv)) if len(menger_curv) > 0 else 0.0,
        effective_dimensionality=compute_effective_dimensionality(hidden_states),
        elongation=compute_elongation(hidden_states)
    )
