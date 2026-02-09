
import pandas as pd
from typing import Dict

def format_metrics_for_display(metrics: Dict) -> pd.DataFrame:
    """
    Format metrics dictionary into a DataFrame for display.
    """
    # implementation placeholder for future expansion
    return pd.DataFrame([metrics])

def get_task_description(task_type: str) -> str:
    """
    Get Russian description for task types.
    """
    descriptions = {
        "continual": "Непрерывное прогнозирование (Natural Language / Grid World)",
        "structured": "Структурированное прогнозирование (Few-Shot Tasks)"
    }
    return descriptions.get(task_type, task_type)
