#!/usr/bin/env python3
"""
Synthetic IoT Sensor Data Generator

Generates realistic time-series data for temperature, humidity, and other IoT sensors
with seasonal patterns, noise, and anomalies for training autoencoders.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os
from typing import Tuple, Dict, List
import json


class SensorDataGenerator:
    """Generate synthetic IoT sensor data with realistic patterns."""
    
    def __init__(self, sampling_freq_minutes: int = 5, total_days: int = 30):
        """
        Initialize data generator.
        
        Args:
            sampling_freq_minutes: Sampling frequency in minutes
            total_days: Total number of days of data to generate
        """
        self.sampling_freq = sampling_freq_minutes
        self.total_days = total_days
        self.samples_per_day = 24 * 60 // sampling_freq_minutes
        self.total_samples = self.samples_per_day * total_days
        
        # Create time index
        start_time = datetime.now() - timedelta(days=total_days)
        self.time_index = pd.date_range(
            start=start_time,
            periods=self.total_samples,
            freq=f'{sampling_freq_minutes}min'
        )
    
    def generate_temperature_data(self, 
                                base_temp: float = 22.0,
                                daily_amplitude: float = 5.0,
                                seasonal_amplitude: float = 8.0,
                                noise_std: float = 0.5) -> np.ndarray:
        """
        Generate realistic temperature data with daily and seasonal patterns.
        
        Args:
            base_temp: Base temperature in Celsius
            daily_amplitude: Daily temperature variation amplitude
            seasonal_amplitude: Seasonal temperature variation amplitude  
            noise_std: Standard deviation of random noise
            
        Returns:
            Temperature time series array
        """
        t = np.arange(self.total_samples)
        
        # Daily pattern (sinusoidal with 24-hour period)
        daily_pattern = daily_amplitude * np.sin(
            2 * np.pi * t / self.samples_per_day - np.pi/2
        )
        
        # Seasonal pattern (slow variation over days)
        seasonal_pattern = seasonal_amplitude * np.sin(
            2 * np.pi * t / (self.samples_per_day * 30)  # 30-day period
        )
        
        # Random walk component for realistic drift
        random_walk = np.cumsum(np.random.normal(0, 0.1, self.total_samples))
        random_walk = random_walk - np.mean(random_walk)  # Center around zero
        
        # Combine all components
        temperature = (base_temp + daily_pattern + seasonal_pattern + 
                      random_walk + np.random.normal(0, noise_std, self.total_samples))
        
        return temperature
    
    def generate_humidity_data(self,
                             base_humidity: float = 50.0,
                             daily_amplitude: float = 15.0,
                             noise_std: float = 2.0,
                             temp_correlation: float = -0.6) -> np.ndarray:
        """
        Generate humidity data correlated with temperature.
        
        Args:
            base_humidity: Base humidity percentage
            daily_amplitude: Daily humidity variation amplitude
            noise_std: Standard deviation of random noise
            temp_correlation: Correlation coefficient with temperature
            
        Returns:
            Humidity time series array
        """
        t = np.arange(self.total_samples)
        
        # Daily pattern (inverse of temperature typically)
        daily_pattern = daily_amplitude * np.sin(
            2 * np.pi * t / self.samples_per_day + np.pi/2
        )
        
        # Random component
        random_component = np.random.normal(0, noise_std, self.total_samples)
        
        # Combine patterns
        humidity = base_humidity + daily_pattern + random_component
        
        # Ensure values stay in valid range [0, 100]
        humidity = np.clip(humidity, 0, 100)
        
        return humidity
    
    def add_anomalies(self, data: np.ndarray, 
                     anomaly_rate: float = 0.01,
                     anomaly_magnitude: float = 5.0) -> Tuple[np.ndarray, List[Dict]]:
        """
        Add random anomalies to the sensor data.
        
        Args:
            data: Original sensor data
            anomaly_rate: Probability of anomaly at each time step
            anomaly_magnitude: Magnitude of anomalies (standard deviations)
            
        Returns:
            Tuple of (data with anomalies, list of anomaly info)
        """
        data_with_anomalies = data.copy()
        anomalies = []
        
        for i in range(len(data)):
            if np.random.random() < anomaly_rate:
                # Generate anomaly
                anomaly_type = np.random.choice(['spike', 'drop', 'drift'])
                
                if anomaly_type == 'spike':
                    # Sudden spike
                    magnitude = np.random.normal(anomaly_magnitude, anomaly_magnitude/2)
                    data_with_anomalies[i] += magnitude
                    anomalies.append({
                        'index': i,
                        'timestamp': self.time_index[i],
                        'type': 'spike',
                        'magnitude': magnitude,
                        'original_value': data[i],
                        'anomaly_value': data_with_anomalies[i]
                    })
                    
                elif anomaly_type == 'drop':
                    # Sudden drop
                    magnitude = np.random.normal(-anomaly_magnitude, anomaly_magnitude/2)
                    data_with_anomalies[i] += magnitude
                    anomalies.append({
                        'index': i,
                        'timestamp': self.time_index[i],
                        'type': 'drop',
                        'magnitude': magnitude,
                        'original_value': data[i],
                        'anomaly_value': data_with_anomalies[i]
                    })
                    
                elif anomaly_type == 'drift':
                    # Gradual drift over several samples
                    drift_duration = np.random.randint(5, 20)
                    drift_magnitude = np.random.normal(anomaly_magnitude, anomaly_magnitude/2)
                    
                    for j in range(drift_duration):
                        if i + j < len(data):
                            drift_value = drift_magnitude * (j + 1) / drift_duration
                            data_with_anomalies[i + j] += drift_value
                    
                    anomalies.append({
                        'index': i,
                        'timestamp': self.time_index[i],
                        'type': 'drift',
                        'duration': drift_duration,
                        'magnitude': drift_magnitude,
                        'start_value': data[i],
                        'end_value': data_with_anomalies[min(i + drift_duration - 1, len(data)-1)]
                    })
        
        return data_with_anomalies, anomalies
    
    def create_windows(self, data: np.ndarray, window_size: int = 50, 
                      step_size: int = 1) -> np.ndarray:
        """
        Create sliding windows from time series data.
        
        Args:
            data: Input time series
            window_size: Size of each window
            step_size: Step size between windows
            
        Returns:
            Array of windows with shape (n_windows, window_size)
        """
        n_windows = (len(data) - window_size) // step_size + 1
        windows = np.zeros((n_windows, window_size))
        
        for i in range(n_windows):
            start_idx = i * step_size
            end_idx = start_idx + window_size
            windows[i] = data[start_idx:end_idx]
        
        return windows
    
    def generate_dataset(self, 
                        include_anomalies: bool = True,
                        window_size: int = 50,
                        save_to_file: bool = True) -> Dict:
        """
        Generate complete synthetic dataset.
        
        Args:
            include_anomalies: Whether to include anomalies in data
            window_size: Size of sliding windows for training
            save_to_file: Whether to save data to files
            
        Returns:
            Dictionary containing generated data and metadata
        """
        print(f"Generating {self.total_days} days of sensor data...")
        print(f"Sampling frequency: {self.sampling_freq} minutes")
        print(f"Total samples: {self.total_samples}")
        
        # Generate sensor data
        temperature = self.generate_temperature_data()
        humidity = self.generate_humidity_data()
        
        # Add anomalies if requested
        anomalies = []
        if include_anomalies:
            print("Adding anomalies...")
            temperature, temp_anomalies = self.add_anomalies(temperature)
            humidity, humidity_anomalies = self.add_anomalies(humidity)
            anomalies = temp_anomalies + humidity_anomalies
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': self.time_index,
            'temperature': temperature,
            'humidity': humidity
        })
        df.set_index('timestamp', inplace=True)
        
        # Create windows for training
        print(f"Creating windows of size {window_size}...")
        temp_windows = self.create_windows(temperature, window_size)
        humidity_windows = self.create_windows(humidity, window_size)
        
        # Combine temperature and humidity windows
        # Shape: (n_windows, window_size, 2) - 2 channels (temp, humidity)
        multi_channel_windows = np.stack([temp_windows, humidity_windows], axis=-1)
        
        # Create train/val/test split (70/15/15)
        total_windows = len(temp_windows)
        train_end = int(0.7 * total_windows)
        val_end = int(0.85 * total_windows)
        
        train_data = temp_windows[:train_end]
        val_data = temp_windows[train_end:val_end]
        test_data = temp_windows[val_end:]
        
        dataset = {
            'raw_data': df,
            'temperature_windows': temp_windows,
            'humidity_windows': humidity_windows,
            'multi_channel_windows': multi_channel_windows,
            'train_data': train_data,
            'val_data': val_data,
            'test_data': test_data,
            'anomalies': anomalies,
            'metadata': {
                'total_samples': self.total_samples,
                'window_size': window_size,
                'sampling_freq_minutes': self.sampling_freq,
                'total_days': self.total_days,
                'n_train': len(train_data),
                'n_val': len(val_data),
                'n_test': len(test_data)
            }
        }
        
        # Save to files if requested
        if save_to_file:
            self.save_dataset(dataset)
        
        print(f"Dataset generated successfully!")
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        print(f"Test samples: {len(test_data)}")
        print(f"Anomalies detected: {len(anomalies)}")
        
        return dataset
    
    def save_dataset(self, dataset: Dict):
        """Save dataset to files."""
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Save raw data
        dataset['raw_data'].to_csv('data/synthetic_sensor_data.csv')
        
        # Save numpy arrays
        np.save('data/train_data.npy', dataset['train_data'])
        np.save('data/val_data.npy', dataset['val_data'])
        np.save('data/test_data.npy', dataset['test_data'])
        np.save('data/multi_channel_windows.npy', dataset['multi_channel_windows'])
        
        # Save metadata and anomalies
        with open('data/metadata.json', 'w') as f:
            json.dump(dataset['metadata'], f, indent=2, default=str)
        
        with open('data/anomalies.json', 'w') as f:
            json.dump(dataset['anomalies'], f, indent=2, default=str)
        
        print("Dataset saved to data/ directory")
    
    def visualize_data(self, dataset: Dict, save_plots: bool = True):
        """Visualize generated sensor data."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Raw sensor data (first 3 days)
        raw_data = dataset['raw_data']
        three_days = raw_data.iloc[:self.samples_per_day * 3]
        
        axes[0, 0].plot(three_days.index, three_days['temperature'], label='Temperature', alpha=0.8)
        axes[0, 0].plot(three_days.index, three_days['humidity'], label='Humidity', alpha=0.8)
        axes[0, 0].set_title('Synthetic Sensor Data (First 3 Days)')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Sample windows
        train_data = dataset['train_data']
        for i in range(5):
            axes[0, 1].plot(train_data[i], alpha=0.6, label=f'Window {i+1}')
        axes[0, 1].set_title('Sample Training Windows')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Temperature')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Data distribution
        axes[1, 0].hist(train_data.flatten(), bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Temperature Distribution')
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Highlight anomalies
        if dataset['anomalies']:
            temp_anomalies = [a for a in dataset['anomalies'] if 'temperature' in str(a.get('timestamp', '')).lower()]
            if temp_anomalies:
                anomaly_indices = [a['index'] for a in temp_anomalies[:10]]  # Show first 10
                anomaly_values = [raw_data['temperature'].iloc[i] for i in anomaly_indices if i < len(raw_data)]
                
                axes[1, 1].scatter(anomaly_indices[:len(anomaly_values)], anomaly_values, 
                                 color='red', s=50, alpha=0.7, label='Anomalies')
                axes[1, 1].plot(raw_data['temperature'].values[:1000], alpha=0.5, label='Temperature')
                axes[1, 1].set_title('Anomaly Detection (First 1000 samples)')
                axes[1, 1].set_xlabel('Sample Index')
                axes[1, 1].set_ylabel('Temperature (°C)')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            os.makedirs('data', exist_ok=True)
            plt.savefig('data/data_visualization.png', dpi=300, bbox_inches='tight')
            print("Visualization saved to data/data_visualization.png")
        
        plt.show()


def main():
    """Main function to generate and visualize synthetic sensor data."""
    print("=" * 60)
    print("TinyML Semantic Compression - Data Generator")
    print("=" * 60)
    
    # Initialize generator
    generator = SensorDataGenerator(
        sampling_freq_minutes=5,  # 5-minute sampling
        total_days=30             # 30 days of data
    )
    
    # Generate dataset
    dataset = generator.generate_dataset(
        include_anomalies=True,
        window_size=50,
        save_to_file=True
    )
    
    # Visualize data
    generator.visualize_data(dataset, save_plots=True)
    
    print("\n" + "=" * 60)
    print("Data generation completed successfully!")
    print("Files saved in data/ directory")
    print("=" * 60)


if __name__ == "__main__":
    main()
