"""
I/O Utilities for Configuration and Results Management.

This module provides functions for saving and loading:
    - YAML configuration files
    - Experiment results (JSON/NPZ format)
    - Model checkpoints
"""

import json
import yaml
import numpy as np
import pickle
import os
from typing import Any, Dict, Optional
from pathlib import Path


def save_config(config: Dict[str, Any], filepath: str):
    """Save configuration dictionary to YAML file.
    
    Args:
        config: Configuration dictionary.
        filepath: Output file path (.yaml).
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def load_config(filepath: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        filepath: Path to YAML file.
        
    Returns:
        Configuration dictionary.
    """
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def save_results(results: Dict[str, Any], filepath: str):
    """Save experiment results to file.
    
    Supports .json, .npz, and .pkl formats based on file extension.
    
    Args:
        results: Results dictionary (must be serializable).
        filepath: Output file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    ext = Path(filepath).suffix.lower()
    
    if ext == '.json':
        # Convert numpy arrays and JAX arrays to lists
        serializable = _make_serializable(results)
        with open(filepath, 'w') as f:
            json.dump(serializable, f, indent=2)
    
    elif ext == '.npz':
        # Save arrays as NPZ
        np.savez(filepath, **_flatten_dict(results))
    
    elif ext == '.pkl':
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
    
    else:
        raise ValueError(f"Unsupported file extension: {ext}. "
                        "Use .json, .npz, or .pkl")


def load_results(filepath: str) -> Dict[str, Any]:
    """Load experiment results from file.
    
    Args:
        filepath: Path to results file.
        
    Returns:
        Results dictionary.
    """
    ext = Path(filepath).suffix.lower()
    
    if ext == '.json':
        with open(filepath, 'r') as f:
            return json.load(f)
    
    elif ext == '.npz':
        data = np.load(filepath)
        return {k: data[k] for k in data.files}
    
    elif ext == '.pkl':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def _make_serializable(obj: Any) -> Any:
    """Convert numpy/JAX arrays to Python native types for JSON serialization.
    
    Args:
        obj: Object to convert.
        
    Returns:
        JSON-serializable version.
    """
    if hasattr(obj, 'tolist'):  # numpy array or JAX array
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(x) for x in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, complex):
        return {'real': obj.real, 'imag': obj.imag}
    return obj


def _flatten_dict(d: Dict, parent_key: str = '', sep: str = '_') -> Dict:
    """Flatten nested dictionary for NPZ storage.
    
    Args:
        d: Nested dictionary.
        parent_key: Parent key prefix.
        sep: Separator.
        
    Returns:
        Flattened dictionary with string keys.
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep).items())
        elif hasattr(v, 'shape'):  # numpy array
            items.append((new_key, v))
        else:
            items.append((new_key, np.array(v)))
    return dict(items)


def ensure_dir(path: str):
    """Ensure directory exists.
    
    Args:
        path: Directory path.
    """
    os.makedirs(path, exist_ok=True)


def get_project_root() -> str:
    """Get the project root directory.
    
    Returns:
        Absolute path to project root.
    """
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
