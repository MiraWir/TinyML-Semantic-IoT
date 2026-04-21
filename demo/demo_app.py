#!/usr/bin/env python3
"""
TinyML Semantic Compression Demo Application

Interactive demo showcasing the semantic compression system for IoT sensor data.
Features real-time visualization, performance metrics, and bandwidth analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Button, Slider
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import json
import os
import sys
from datetime import datetime
import queue
import random

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'train'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'utils'))

from train_mlp_ae import MLPAutoencoder
from preprocessing import DataPreprocessor


class SemanticCompressionDemo:
    """Main demo application for semantic compression."""
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.is_running = False
        self.demo_data = []
        self.compressed_data = []
        self.reconstructed_data = []
        
        # Performance metrics
        self.total_samples = 0
        self.total_bytes_original = 0
        self.total_bytes_compressed = 0
        self.compression_times = []
        self.reconstruction_times = []
        
        # Initialize GUI
        self.setup_gui()
        
        # Load model
        self.load_models()
        
        # Start data generation
        self.start_demo()
    
    def load_models(self):
        """Load trained models for demo."""
        try:
            print("Loading models for demo...")
            
            # Load autoencoder
            self.model = MLPAutoencoder(
                input_dim=50,
                latent_dim=8,
                hidden_dims=[32, 16],
                activation='relu'
            )
            
            if os.path.exists('models/mlp_autoencoder.keras'):
                self.model.load_model('models')
                self.preprocessor = self.model.preprocessor
                print("✓ Models loaded successfully")
            else:
                print("⚠ Models not found, using untrained model")
                self.model.build_autoencoder()
                self.preprocessor = DataPreprocessor(scaler_type='standard')
                
        except Exception as e:
            print(f"Error loading models: {e}")
            messagebox.showerror("Error", f"Failed to load models: {e}")
    
    def setup_gui(self):
        """Setup the GUI interface."""
        self.root = tk.Tk()
        self.root.title("TinyML Semantic Compression Demo")
        self.root.geometry("1200x800")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="TinyML Semantic Compression Demo", 
                              font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=10)
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Start/Stop button
        self.start_button = ttk.Button(control_frame, text="Start Demo", 
                                   command=self.toggle_demo)
        self.start_button.grid(row=0, column=0, padx=5, pady=5)
        
        # Reset button
        reset_button = ttk.Button(control_frame, text="Reset", command=self.reset_demo)
        reset_button.grid(row=0, column=1, padx=5, pady=5)
        
        # Save data button
        save_button = ttk.Button(control_frame, text="Save Results", command=self.save_results)
        save_button.grid(row=0, column=2, padx=5, pady=5)
        
        # Metrics panel
        metrics_frame = ttk.LabelFrame(main_frame, text="Performance Metrics", padding="10")
        metrics_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Metrics labels
        self.samples_label = ttk.Label(metrics_frame, text="Samples: 0")
        self.samples_label.grid(row=0, column=0, sticky=tk.W, pady=2)
        
        self.compression_ratio_label = ttk.Label(metrics_frame, text="Compression: 0.0x")
        self.compression_ratio_label.grid(row=1, column=0, sticky=tk.W, pady=2)
        
        self.bandwidth_saving_label = ttk.Label(metrics_frame, text="Bandwidth Saving: 0.0%")
        self.bandwidth_saving_label.grid(row=2, column=0, sticky=tk.W, pady=2)
        
        self.mse_label = ttk.Label(metrics_frame, text="MSE: 0.000")
        self.mse_label.grid(row=3, column=0, sticky=tk.W, pady=2)
        
        self.avg_compression_time_label = ttk.Label(metrics_frame, text="Avg Compression: 0.0ms")
        self.avg_compression_time_label.grid(row=4, column=0, sticky=tk.W, pady=2)
        
        # Status panel
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="10")
        status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=5)
        
        self.status_label = ttk.Label(status_frame, text="Ready", foreground="green")
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        # Progress bar
        self.progress = ttk.Progressbar(status_frame, length=300, mode='indeterminate')
        self.progress.grid(row=1, column=0, pady=5)
        
        # Visualization area
        viz_frame = ttk.LabelFrame(main_frame, text="Real-time Visualization", padding="10")
        viz_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Create matplotlib figure
        self.setup_visualization(viz_frame)
        
    def setup_visualization(self, parent):
        """Setup matplotlib visualization."""
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        
        # Create figure with subplots
        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(3, 1, figsize=(12, 8))
        
        # Original data plot
        self.ax1.set_title('Original Sensor Data')
        self.ax1.set_xlabel('Time Step')
        self.ax1.set_ylabel('Value')
        self.ax1.grid(True, alpha=0.3)
        self.line_original, = self.ax1.plot([], [], 'b-', label='Original', linewidth=2)
        self.ax1.legend()
        
        # Compressed vs Reconstructed plot
        self.ax2.set_title('Compressed vs Reconstructed')
        self.ax2.set_xlabel('Time Step')
        self.ax2.set_ylabel('Value')
        self.ax2.grid(True, alpha=0.3)
        self.line_compressed, = self.ax2.plot([], [], 'r--', label='Compressed (Latent)', linewidth=1, alpha=0.7)
        self.line_reconstructed, = self.ax2.plot([], [], 'g-', label='Reconstructed', linewidth=2)
        self.ax2.legend()
        
        # Error plot
        self.ax3.set_title('Reconstruction Error')
        self.ax3.set_xlabel('Time Step')
        self.ax3.set_ylabel('Error')
        self.ax3.grid(True, alpha=0.3)
        self.line_error, = self.ax3.plot([], [], 'r-', label='MSE', linewidth=2)
        self.ax3.legend()
        
        plt.tight_layout()
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=0, column=0)
    
    def start_demo(self):
        """Start the demo."""
        if not self.is_running:
            self.is_running = True
            self.start_button.config(text="Stop Demo")
            self.status_label.config(text="Running", foreground="blue")
            self.progress.start(10)
            
            # Start data generation thread
            self.data_thread = threading.Thread(target=self.generate_demo_data)
            self.data_thread.daemon = True
            self.data_thread.start()
            
            # Start visualization update
            self.update_visualization()
    
    def stop_demo(self):
        """Stop the demo."""
        self.is_running = False
        self.start_button.config(text="Start Demo")
        self.status_label.config(text="Stopped", foreground="red")
        self.progress.stop()
    
    def toggle_demo(self):
        """Toggle demo start/stop."""
        if self.is_running:
            self.stop_demo()
        else:
            self.start_demo()
    
    def reset_demo(self):
        """Reset demo data."""
        self.stop_demo()
        self.demo_data = []
        self.compressed_data = []
        self.reconstructed_data = []
        self.total_samples = 0
        self.total_bytes_original = 0
        self.total_bytes_compressed = 0
        self.compression_times = []
        self.reconstruction_times = []
        
        # Clear plots
        self.line_original.set_data([], [])
        self.line_reconstructed.set_data([], [])
        self.line_compressed.set_data([], [])
        self.line_error.set_data([], [])
        
        # Reset metrics
        self.update_metrics_display()
        self.canvas.draw()
        
        self.status_label.config(text="Reset", foreground="orange")
    
    def generate_demo_data(self):
        """Generate realistic demo data."""
        while self.is_running:
            try:
                # Generate sensor window (50 samples)
                t = np.arange(50)
                
                # Create realistic temperature pattern
                base_temp = 20 + 5 * np.sin(2 * np.pi * t / 50)
                noise = np.random.normal(0, 0.5, 50)
                sensor_window = base_temp + noise
                
                # Add occasional anomalies
                if random.random() < 0.1:  # 10% chance of anomaly
                    anomaly_pos = random.randint(10, 40)
                    sensor_window[anomaly_pos] += random.uniform(-5, 5)
                
                # Process through autoencoder
                start_time = time.time()
                
                # Preprocess
                processed_window = self.preprocessor.transform(sensor_window.reshape(1, -1))
                
                # Encode to latent
                latent = self.model.get_latent_representation(processed_window)[0]
                
                # Decode back
                reconstructed = self.model.reconstruct_from_latent(latent.reshape(1, -1))[0]
                
                end_time = time.time()
                
                # Store results
                self.demo_data.append(sensor_window)
                self.compressed_data.append(latent)
                self.reconstructed_data.append(reconstructed)
                
                # Update metrics
                self.total_samples += 1
                self.total_bytes_original += 50 * 4  # 50 float32 values
                self.total_bytes_compressed += 8 * 4   # 8 float32 values
                self.compression_times.append((end_time - start_time) * 1000)  # ms
                
                # Keep only recent data for visualization
                max_display = 500
                if len(self.demo_data) > max_display:
                    self.demo_data = self.demo_data[-max_display:]
                    self.compressed_data = self.compressed_data[-max_display:]
                    self.reconstructed_data = self.reconstructed_data[-max_display:]
                
                # Control generation rate
                time.sleep(0.1)  # 10 windows per second
                
            except Exception as e:
                print(f"Error generating demo data: {e}")
                break
    
    def update_visualization(self):
        """Update the visualization plots."""
        if self.is_running and len(self.demo_data) > 0:
            try:
                # Prepare data for plotting
                recent_samples = min(len(self.demo_data), 200)
                
                # Flatten recent data for plotting
                original_flat = np.concatenate(self.demo_data[-recent_samples:])
                reconstructed_flat = np.concatenate(self.reconstructed_data[-recent_samples:])
                
                # Create x-axis
                x_original = np.arange(len(original_flat))
                x_reconstructed = np.arange(len(reconstructed_flat))
                
                # Update original data plot
                self.line_original.set_data(x_original, original_flat)
                
                # Update reconstructed data plot
                self.line_reconstructed.set_data(x_reconstructed, reconstructed_flat)
                
                # Update compressed data (show latent values)
                if len(self.compressed_data) > 0:
                    recent_latent = self.compressed_data[-1]  # Latest latent vector
                    latent_expanded = np.repeat(recent_latent, 50/8)[:50]  # Expand to match window size
                    x_latent = np.arange(len(latent_expanded))
                    self.line_compressed.set_data(x_latent, latent_expanded)
                
                # Calculate and update error
                if len(original_flat) > 0 and len(reconstructed_flat) > 0:
                    min_len = min(len(original_flat), len(reconstructed_flat))
                    error = np.abs(original_flat[:min_len] - reconstructed_flat[:min_len])
                    
                    # Calculate moving average MSE
                    window_size = 50
                    if len(error) >= window_size:
                        mse_window = [np.mean(error[i:i+window_size]**2) 
                                     for i in range(len(error) - window_size + 1)]
                        x_error = np.arange(window_size-1, len(error))
                        self.line_error.set_data(x_error, mse_window)
                
                # Update axes limits
                if len(x_original) > 0:
                    self.ax1.set_xlim(0, max(200, len(x_original)))
                    self.ax1.set_ylim(np.min(original_flat) - 2, np.max(original_flat) + 2)
                    
                    self.ax2.set_xlim(0, max(200, len(x_reconstructed)))
                    self.ax2.set_ylim(np.min(reconstructed_flat) - 2, np.max(reconstructed_flat) + 2)
                
                # Redraw canvas
                self.canvas.draw()
                
                # Update metrics
                self.update_metrics_display()
                
            except Exception as e:
                print(f"Error updating visualization: {e}")
        
        # Schedule next update
        if self.is_running:
            self.root.after(100, self.update_visualization)  # Update every 100ms
    
    def update_metrics_display(self):
        """Update metrics display."""
        if self.total_samples > 0:
            # Calculate compression ratio
            compression_ratio = self.total_bytes_original / self.total_bytes_compressed
            bandwidth_saving = (1 - 1/compression_ratio) * 100
            
            # Calculate MSE
            mse = 0
            if len(self.demo_data) > 0 and len(self.reconstructed_data) > 0:
                for orig, recon in zip(self.demo_data[-10:], self.reconstructed_data[-10:]):
                    mse += np.mean((orig - recon) ** 2)
                mse /= min(len(self.demo_data), len(self.reconstructed_data))
            
            # Calculate average compression time
            avg_compression_time = np.mean(self.compression_times) if self.compression_times else 0
            
            # Update labels
            self.samples_label.config(text=f"Samples: {self.total_samples:,}")
            self.compression_ratio_label.config(text=f"Compression: {compression_ratio:.2f}x")
            self.bandwidth_saving_label.config(text=f"Bandwidth Saving: {bandwidth_saving:.1f}%")
            self.mse_label.config(text=f"MSE: {mse:.6f}")
            self.avg_compression_time_label.config(text=f"Avg Compression: {avg_compression_time:.2f}ms")
    
    def save_results(self):
        """Save demo results to file."""
        if len(self.demo_data) == 0:
            messagebox.showwarning("No Data", "No demo data to save")
            return
        
        try:
            # Create results directory
            os.makedirs('demo/results', exist_ok=True)
            
            # Generate filename with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'demo/results/demo_results_{timestamp}.json'
            
            # Prepare results data
            results = {
                'demo_info': {
                    'timestamp': timestamp,
                    'total_samples': self.total_samples,
                    'model_config': {
                        'input_dim': 50,
                        'latent_dim': 8,
                        'hidden_dims': [32, 16]
                    }
                },
                'performance_metrics': {
                    'compression_ratio': self.total_bytes_original / self.total_bytes_compressed,
                    'bandwidth_saving_percent': (1 - self.total_bytes_compressed / self.total_bytes_original) * 100,
                    'total_bytes_original': self.total_bytes_original,
                    'total_bytes_compressed': self.total_bytes_compressed,
                    'avg_compression_time_ms': np.mean(self.compression_times) if self.compression_times else 0,
                    'avg_mse': np.mean([np.mean((orig - recon) ** 2) 
                                       for orig, recon in zip(self.demo_data, self.reconstructed_data)])
                },
                'sample_data': {
                    'original_samples': [window.tolist() for window in self.demo_data[-10:]],
                    'compressed_samples': [latent.tolist() for latent in self.compressed_data[-10:]],
                    'reconstructed_samples': [window.tolist() for window in self.reconstructed_data[-10:]]
                }
            }
            
            # Save to file
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2)
            
            messagebox.showinfo("Success", f"Results saved to {filename}")
            print(f"Demo results saved to {filename}")
            
        except Exception as e:
            error_msg = f"Failed to save results: {e}"
            messagebox.showerror("Error", error_msg)
            print(error_msg)
    
    def run(self):
        """Run the GUI application."""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        """Handle application closing."""
        self.stop_demo()
        self.root.destroy()


def main():
    """Main demo function."""
    print("=" * 60)
    print("TinyML Semantic Compression Demo")
    print("=" * 60)
    print("Starting interactive demo application...")
    print("Features:")
    print("- Real-time sensor data compression")
    print("- Live visualization of compression performance")
    print("- Bandwidth savings analysis")
    print("- Interactive controls")
    print("=" * 60)
    
    # Create and run demo
    demo = SemanticCompressionDemo()
    demo.run()


if __name__ == "__main__":
    main()
