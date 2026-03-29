#!/usr/bin/env python3
"""
Data Preprocessing Utilities for TinyML Semantic Compression

Provides functions for data normalization, windowing, and preprocessing
for autoencoder training on IoT sensor data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Dict, Optional, Union
import pickle
import os


class DataPreprocessor:
    """Handles preprocessing of IoT sensor data for autoencoder training."""
    
    def __init__(self, scaler_type: str = 'standard'):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: Type of scaler ('standard' or 'minmax')
        """
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
        self.is_fitted = False
        
    def fit(self, data: np.ndarray) -> 'DataPreprocessor':
        """
        Fit the scaler to the data.
        
        Args:
            data: Input data of shape (n_samples, n_features) or (n_samples, window_size, n_channels)
            
        Returns:
            Self for method chaining
        """
        # Flatten data if 3D (windows, time_steps, channels)
        if len(data.shape) == 3:
            flat_data = data.reshape(-1, data.shape[-1])
        else:
            flat_data = data
            
        self.scaler.fit(flat_data)
        self.is_fitted = True
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted scaler.
        
        Args:
            data: Input data to transform
            
        Returns:
            Transformed data
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        original_shape = data.shape
        
        # Flatten data if 3D
        if len(data.shape) == 3:
            flat_data = data.reshape(-1, data.shape[-1])
            transformed_flat = self.scaler.transform(flat_data)
            return transformed_flat.reshape(original_shape)
        else:
            return self.scaler.transform(data)
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit scaler and transform data in one step."""
        return self.fit(data).transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform data back to original scale.
        
        Args:
            data: Scaled data
            
        Returns:
            Data in original scale
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
            
        original_shape = data.shape
        
        # Flatten data if 3D
        if len(data.shape) == 3:
            flat_data = data.reshape(-1, data.shape[-1])
            transformed_flat = self.scaler.inverse_transform(flat_data)
            return transformed_flat.reshape(original_shape)
        else:
            return self.scaler.inverse_transform(data)
    
    def save_scaler(self, filepath: str):
        """Save the fitted scaler to file."""
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Cannot save.")
            
        with open(filepath, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Scaler saved to {filepath}")
    
    def load_scaler(self, filepath: str):
        """Load a fitted scaler from file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Scaler file not found: {filepath}")
            
        with open(filepath, 'rb') as f:
            self.scaler = pickle.load(f)
        self.is_fitted = True
        print(f"Scaler loaded from {filepath}")


def create_sliding_windows(data: np.ndarray, 
                          window_size: int = 50,
                          step_size: int = 1,
                          normalize_window: bool = False) -> np.ndarray:
    """
    Create sliding windows from time series data.
    
    Args:
        data: Input time series of shape (n_samples, n_features)
        window_size: Size of each window
        step_size: Step size between windows
        normalize_window: Whether to normalize each window individually
        
    Returns:
        Array of windows with shape (n_windows, window_size, n_features)
    """
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    
    n_samples, n_features = data.shape
    n_windows = (n_samples - window_size) // step_size + 1
    
    windows = np.zeros((n_windows, window_size, n_features))
    
    for i in range(n_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        window_data = data[start_idx:end_idx]
        
        if normalize_window:
            # Normalize each window individually
            window_mean = np.mean(window_data, axis=0)
            window_std = np.std(window_data, axis=0)
            window_std[window_std == 0] = 1  # Avoid division by zero
            window_data = (window_data - window_mean) / window_std
        
        windows[i] = window_data
    
    return windows


def add_gaussian_noise(data: np.ndarray, 
                      noise_factor: float = 0.01) -> np.ndarray:
    """
    Add Gaussian noise to data for data augmentation.
    
    Args:
        data: Input data
        noise_factor: Standard deviation of noise relative to data std
        
    Returns:
        Data with added noise
    """
    noise = np.random.normal(0, noise_factor * np.std(data), data.shape)
    return data + noise


def create_anomaly_windows(data: np.ndarray,
                          anomaly_indices: list,
                          window_size: int = 50,
                          context_size: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create windows centered around anomalies for training.
    
    Args:
        data: Input time series
        anomaly_indices: List of anomaly indices
        window_size: Size of windows to extract
        context_size: Context around anomaly to include
        
    Returns:
        Tuple of (normal_windows, anomaly_windows)
    """
    normal_windows = []
    anomaly_windows = []
    
    # Create normal windows (excluding anomalies)
    for i in range(0, len(data) - window_size, window_size // 2):
        window_start = i
        window_end = i + window_size
        
        # Check if window contains anomalies
        has_anomaly = any(window_start <= idx < window_end for idx in anomaly_indices)
        
        if not has_anomaly:
            normal_windows.append(data[window_start:window_end])
    
    # Create anomaly windows
    for anomaly_idx in anomaly_indices:
        window_start = max(0, anomaly_idx - context_size)
        window_end = min(len(data), anomaly_idx + context_size)
        
        if window_end - window_start >= window_size:
            # Extract window around anomaly
            if window_end - window_start > window_size:
                # Center the anomaly in the window
                center_pos = window_size // 2
                window_start = anomaly_idx - center_pos
                window_end = window_start + window_size
                window_start = max(0, window_start)
                window_end = min(len(data), window_end)
            
            anomaly_windows.append(data[window_start:window_end])
    
    return np.array(normal_windows), np.array(anomaly_windows)


def split_data(data: np.ndarray,
              train_ratio: float = 0.7,
              val_ratio: float = 0.15,
              shuffle: bool = True,
              random_seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        data: Input data
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        shuffle: Whether to shuffle data before splitting
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    if shuffle:
        np.random.seed(random_seed)
        indices = np.random.permutation(len(data))
        data = data[indices]
    
    n_samples = len(data)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_data = data[:n_train]
    val_data = data[n_train:n_train + n_val]
    test_data = data[n_train + n_val:]
    
    print(f"Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
    
    return train_data, val_data, test_data


def calculate_data_statistics(data: np.ndarray) -> Dict:
    """
    Calculate comprehensive statistics for the dataset.
    
    Args:
        data: Input data
        
    Returns:
        Dictionary of statistics
    """
    stats = {
        'shape': data.shape,
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75),
        'range': np.max(data) - np.min(data),
        'skewness': float(pd.Series(data.flatten()).skew()),
        'kurtosis': float(pd.Series(data.flatten()).kurtosis())
    }
    
    return stats


def validate_data_quality(data: np.ndarray, 
                         max_nan_ratio: float = 0.01,
                         max_inf_ratio: float = 0.01) -> Dict:
    """
    Validate data quality and report issues.
    
    Args:
        data: Input data
        max_nan_ratio: Maximum allowed ratio of NaN values
        max_inf_ratio: Maximum allowed ratio of infinite values
        
    Returns:
        Dictionary with validation results
    """
    total_elements = np.prod(data.shape)
    nan_count = np.sum(np.isnan(data))
    inf_count = np.sum(np.isinf(data))
    
    validation_results = {
        'total_elements': total_elements,
        'nan_count': nan_count,
        'inf_count': inf_count,
        'nan_ratio': nan_count / total_elements,
        'inf_ratio': inf_count / total_elements,
        'is_valid': (nan_count / total_elements <= max_nan_ratio and 
                    inf_count / total_elements <= max_inf_ratio),
        'has_issues': nan_count > 0 or inf_count > 0
    }
    
    return validation_results


def preprocess_for_deployment(data: np.ndarray,
                             target_dtype: np.dtype = np.float32,
                             clip_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    Preprocess data for MCU deployment.
    
    Args:
        data: Input data
        target_dtype: Target data type for MCU
        clip_range: Optional range to clip values to
        
    Returns:
        Preprocessed data ready for deployment
    """
    # Convert to target data type
    processed_data = data.astype(target_dtype)
    
    # Clip values if range specified
    if clip_range is not None:
        min_val, max_val = clip_range
        processed_data = np.clip(processed_data, min_val, max_val)
    
    return processed_data


def main():
    """Example usage of preprocessing functions."""
    print("=" * 60)
    print("Data Preprocessing Utilities - Example Usage")
    print("=" * 60)
    
    # Generate sample data
    np.random.seed(42)
    sample_data = np.random.randn(1000, 1) * 2 + 20  # Temperature-like data
    
    print(f"Sample data shape: {sample_data.shape}")
    
    # Create sliding windows
    windows = create_sliding_windows(sample_data, window_size=50, step_size=10)
    print(f"Windows shape: {windows.shape}")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(scaler_type='standard')
    
    # Fit and transform data
    normalized_data = preprocessor.fit_transform(windows)
    print(f"Normalized data shape: {normalized_data.shape}")
    
    # Calculate statistics
    stats = calculate_data_statistics(normalized_data)
    print(f"Data statistics: {stats}")
    
    # Validate data quality
    validation = validate_data_quality(normalized_data)
    print(f"Data validation: {validation}")
    
    # Split data
    train, val, test = split_data(normalized_data)
    
    # Save preprocessor
    os.makedirs('models', exist_ok=True)
    preprocessor.save_scaler('models/preprocessor.pkl')
    
    print("\nPreprocessing example completed successfully!")


if __name__ == "__main__":
    main()
