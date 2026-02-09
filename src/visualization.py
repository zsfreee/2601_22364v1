
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from typing import Dict

def plot_trajectory_3d(trajectory: np.ndarray, title: str = "Neural Trajectory (PCA projected)") -> go.Figure:
    """
    Create a 3D scatter plot of the neural trajectory.
    If dimensions > 3, we use the first 3 components.
    """
    # Identify dimensions to plot
    dims = trajectory.shape[1]
    if dims < 3:
        # Pad with zeros if less than 3D (unlikely given default hidden_dim=64)
        padded = np.zeros((trajectory.shape[0], 3))
        padded[:, :dims] = trajectory
        data = padded
    else:
        # Simple projection: take first 3 coords (in real app, would use PCA)
        data = trajectory[:, :3]
        
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    
    # Create color gradient along the trajectory (Time)
    colors = list(range(len(x)))
    
    fig = go.Figure(data=[go.Scatter3d(
        x=x, y=y, z=z,
        mode='lines+markers',
        marker=dict(
            size=4,
            color=colors,
            colorscale='Viridis',
            opacity=0.8,
            showscale=True,
            colorbar=dict(title="Time Step")
        ),
        line=dict(
            color='darkblue',
            width=2
        )
    )])
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="PC1",
            yaxis_title="PC2",
            zaxis_title="PC3"
        ),
        margin=dict(r=0, b=0, l=0, t=40)
    )
    
    return fig

def plot_curvature_by_layer(layer_curvatures: Dict[int, float]) -> go.Figure:
    """
    Create a bar chart of mean curvature by layer.
    """
    layers = sorted(layer_curvatures.keys())
    curvatures = [layer_curvatures[layer_idx] for layer_idx in layers]
    
    df = pd.DataFrame({
        "Layer": layers,
        "Curvature": curvatures
    })
    
    fig = px.bar(
        df, x="Layer", y="Curvature",
        title="Curvature per Layer",
        labels={"Curvature": "Mean Curvature (rad)", "Layer": "Layer Index"},
        color="Curvature",
        color_continuous_scale="RdBu_r"  # Red (high curve) to Blue (straight)
    )
    
    fig.update_layout(
        xaxis=dict(tickmode='linear', dtick=5),
        yaxis=dict(range=[0, max(curvatures) * 1.1])
    )
    
    return fig

def plot_phase_straightening(
    phase_data: Dict[str, Dict[int, float]]
) -> go.Figure:
    """
    Plot straightening score across shots for different phases (Question, Transition, Answer).
    """
    data = []
    
    phase_map = {
        "question": "Question (Вопрос)",
        "transition": "Transition (Переход)",
        "answer": "Answer (Ответ)"
    }
    
    for phase, shots_data in phase_data.items():
        for shot, score in shots_data.items():
            data.append({
                "Phase": phase_map.get(phase, phase),
                "Shots": shot,
                "Straightening Score": score
            })
            
    df = pd.DataFrame(data)
    
    fig = px.line(
        df, x="Shots", y="Straightening Score", color="Phase",
        markers=True,
        title="Straightening by Phase (Few-Shot Analysis)",
        labels={"Shots": "Number of Examples (k-shot)"}
    )
    
    fig.update_layout(
        yaxis_title="Straightening Score (S)",
        xaxis=dict(dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig
