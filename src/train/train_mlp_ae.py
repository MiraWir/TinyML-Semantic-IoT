#!/usr/bin/env python3
"""
MLP Autoencoder Training for TinyML Semantic Compression

Implements a Multi-Layer Perceptron Autoencoder for compressing IoT sensor data.
Designed to run efficiently on microcontrollers with limited resources.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import os
import json
from typing import Tuple, Dict, Optional
import time
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import our preprocessing utilities
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from preprocessing import DataPreprocessor


class MLPAutoencoder:
    """Multi-Layer Perceptron Autoencoder for IoT sensor data compression."""
    
    def __init__(self, 
                 input_dim: int = 50,
                 latent_dim: int = 8,
                 hidden_dims: list = [32, 16],
                 activation: str = 'relu',
                 dropout_rate: float = 0.1):
        """
        Initialize MLP Autoencoder.
        
        Args:
            input_dim: Dimension of input data (window size)
            latent_dim: Dimension of latent representation
            hidden_dims: List of hidden layer dimensions
            activation: Activation function for hidden layers
            dropout_rate: Dropout rate for regularization
        """
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout_rate = dropout_rate
        
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        self.history = None
        self.preprocessor = DataPreprocessor(scaler_type='standard')
        
    def build_encoder(self) -> keras.Model:
        """Build the encoder part of the autoencoder."""
        inputs = keras.Input(shape=(self.input_dim,), name='encoder_input')
        
        x = inputs
        for i, dim in enumerate(self.hidden_dims):
            x = layers.Dense(dim, activation=self.activation, 
                           name=f'encoder_hidden_{i+1}')(x)
            if self.dropout_rate > 0:
                x = layers.Dropout(self.dropout_rate, name=f'encoder_dropout_{i+1}')(x)
        
        # Latent representation
        latent = layers.Dense(self.latent_dim, activation='linear', 
                            name='latent_representation')(x)
        
        encoder = keras.Model(inputs, latent, name='encoder')
        return encoder
    
    def build_decoder(self) -> keras.Model:
        """Build the decoder part of the autoencoder."""
        latent_inputs = keras.Input(shape=(self.latent_dim,), name='decoder_input')
        
        x = latent_inputs
        # Reverse the hidden dimensions
        reversed_dims = list(reversed(self.hidden_dims))
        for i, dim in enumerate(reversed_dims):
            x = layers.Dense(dim, activation=self.activation,
                           name=f'decoder_hidden_{i+1}')(x)
            if self.dropout_rate > 0:
                x = layers.Dropout(self.dropout_rate, name=f'decoder_dropout_{i+1}')(x)
        
        # Output layer
        outputs = layers.Dense(self.input_dim, activation='linear', 
                             name='decoder_output')(x)
        
        decoder = keras.Model(latent_inputs, outputs, name='decoder')
        return decoder
    
    def build_autoencoder(self) -> keras.Model:
        """Build the complete autoencoder model."""
        self.encoder = self.build_encoder()
        self.decoder = self.build_decoder()
        
        # Combine encoder and decoder
        inputs = keras.Input(shape=(self.input_dim,), name='autoencoder_input')
        latent = self.encoder(inputs)
        outputs = self.decoder(latent)
        
        self.autoencoder = keras.Model(inputs, outputs, name='mlp_autoencoder')
        
        # Compile model
        self.autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return self.autoencoder
    
    def train(self, 
              train_data: np.ndarray,
              val_data: np.ndarray,
              epochs: int = 100,
              batch_size: int = 32,
              early_stopping_patience: int = 10,
              verbose: int = 1) -> Dict:
        """
        Train the autoencoder.
        
        Args:
            train_data: Training data
            val_data: Validation data
            epochs: Number of training epochs
            batch_size: Batch size for training
            early_stopping_patience: Patience for early stopping
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.autoencoder is None:
            self.build_autoencoder()
        
        # Preprocess data
        print("Preprocessing data...")
        train_data_processed = self.preprocessor.fit_transform(train_data)
        val_data_processed = self.preprocessor.transform(val_data)
        
        # Setup callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print(f"Training MLP Autoencoder...")
        print(f"Input dimension: {self.input_dim}")
        print(f"Latent dimension: {self.latent_dim}")
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        start_time = time.time()
        
        self.history = self.autoencoder.fit(
            train_data_processed,
            train_data_processed,  # Autoencoder reconstructs input
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(val_data_processed, val_data_processed),
            callbacks=callback_list,
            verbose=verbose
        )
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        return {
            'history': self.history.history,
            'training_time': training_time,
            'final_train_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history['val_loss'][-1]
        }
    
    def evaluate(self, test_data: np.ndarray) -> Dict:
        """
        Evaluate the autoencoder on test data.
        
        Args:
            test_data: Test data
            
        Returns:
            Evaluation metrics
        """
        if self.autoencoder is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Preprocess test data
        test_data_processed = self.preprocessor.transform(test_data)
        
        # Get predictions
        predictions_processed = self.autoencoder.predict(test_data_processed, verbose=0)
        
        # Inverse transform to original scale
        predictions = self.preprocessor.inverse_transform(predictions_processed)
        
        # Calculate metrics
        mse = mean_squared_error(test_data.flatten(), predictions.flatten())
        mae = mean_absolute_error(test_data.flatten(), predictions.flatten())
        rmse = np.sqrt(mse)
        
        # Calculate compression ratio
        original_size = test_data.shape[1] * 4  # float32 = 4 bytes
        compressed_size = self.latent_dim * 4   # float32 = 4 bytes
        compression_ratio = original_size / compressed_size
        
        # Calculate percentage error
        mean_value = np.mean(np.abs(test_data))
        mae_percentage = (mae / mean_value) * 100 if mean_value > 0 else 0
        
        return {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'mae_percentage': float(mae_percentage),
            'compression_ratio': float(compression_ratio),
            'original_size_bytes': original_size,
            'compressed_size_bytes': compressed_size,
            'size_reduction_percent': float((1 - 1/compression_ratio) * 100)
        }
    
    def get_latent_representation(self, data: np.ndarray) -> np.ndarray:
        """Get latent representation of input data."""
        if self.encoder is None:
            raise ValueError("Model not built. Call build_autoencoder() first.")
        
        data_processed = self.preprocessor.transform(data)
        latent = self.encoder.predict(data_processed, verbose=0)
        return latent
    
    def reconstruct_from_latent(self, latent: np.ndarray) -> np.ndarray:
        """Reconstruct data from latent representation."""
        if self.decoder is None:
            raise ValueError("Model not built. Call build_autoencoder() first.")
        
        reconstructed_processed = self.decoder.predict(latent, verbose=0)
        reconstructed = self.preprocessor.inverse_transform(reconstructed_processed)
        return reconstructed
    
    def save_model(self, save_dir: str = 'models'):
        """Save the trained model and preprocessor."""
        os.makedirs(save_dir, exist_ok=True)
        
        if self.autoencoder is not None:
            # Save complete autoencoder in native Keras format
            self.autoencoder.save(f'{save_dir}/mlp_autoencoder.keras')
            
            # Save encoder and decoder separately
            self.encoder.save(f'{save_dir}/mlp_encoder.keras')
            self.decoder.save(f'{save_dir}/mlp_decoder.keras')
            
            # Save preprocessor
            self.preprocessor.save_scaler(f'{save_dir}/mlp_preprocessor.pkl')
            
            # Save model configuration
            config = {
                'input_dim': self.input_dim,
                'latent_dim': self.latent_dim,
                'hidden_dims': self.hidden_dims,
                'activation': self.activation,
                'dropout_rate': self.dropout_rate
            }
            
            with open(f'{save_dir}/mlp_config.json', 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f"Model saved to {save_dir}/")
    
    def load_model(self, save_dir: str = 'models'):
        """Load a trained model and preprocessor."""
        # Load configuration
        with open(f'{save_dir}/mlp_config.json', 'r') as f:
            config = json.load(f)
        
        # Set model parameters
        self.input_dim = config['input_dim']
        self.latent_dim = config['latent_dim']
        self.hidden_dims = config['hidden_dims']
        self.activation = config['activation']
        self.dropout_rate = config['dropout_rate']
        
        # Load models
        self.autoencoder = keras.models.load_model(f'{save_dir}/mlp_autoencoder.keras')
        self.encoder = keras.models.load_model(f'{save_dir}/mlp_encoder.keras')
        self.decoder = keras.models.load_model(f'{save_dir}/mlp_decoder.keras')
        
        # Load preprocessor
        self.preprocessor.load_scaler(f'{save_dir}/mlp_preprocessor.pkl')
        
        print(f"Model loaded from {save_dir}/")
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history."""
        if self.history is None:
            print("No training history available.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss (MSE)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # MAE plot
        ax2.plot(self.history.history['mae'], label='Training MAE')
        ax2.plot(self.history.history['val_mae'], label='Validation MAE')
        ax2.set_title('Model MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_reconstruction_examples(self, test_data: np.ndarray, 
                                   n_examples: int = 5,
                                   save_path: Optional[str] = None):
        """Plot reconstruction examples."""
        if self.autoencoder is None:
            print("Model not trained. Call train() first.")
            return
        
        # Get reconstructions
        test_data_processed = self.preprocessor.transform(test_data)
        predictions_processed = self.autoencoder.predict(test_data_processed, verbose=0)
        predictions = self.preprocessor.inverse_transform(predictions_processed)
        
        # Select random examples
        indices = np.random.choice(len(test_data), n_examples, replace=False)
        
        fig, axes = plt.subplots(n_examples, 1, figsize=(12, 3*n_examples))
        if n_examples == 1:
            axes = [axes]
        
        for i, idx in enumerate(indices):
            original = test_data[idx]
            reconstructed = predictions[idx]
            
            axes[i].plot(original, label='Original', alpha=0.8)
            axes[i].plot(reconstructed, label='Reconstructed', alpha=0.8, linestyle='--')
            axes[i].set_title(f'Example {i+1} - Sample {idx}')
            axes[i].set_xlabel('Time Step')
            axes[i].set_ylabel('Value')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Reconstruction examples saved to {save_path}")
        
        plt.show()


def main():
    """Main training function."""
    print("=" * 60)
    print("MLP Autoencoder Training - TinyML Semantic Compression")
    print("=" * 60)
    
    # Load data
    print("Loading training data...")
    train_data = np.load('data/train_data.npy')
    val_data = np.load('data/val_data.npy')
    test_data = np.load('data/test_data.npy')
    
    print(f"Data shapes - Train: {train_data.shape}, Val: {val_data.shape}, Test: {test_data.shape}")
    
    # Initialize and train model
    model = MLPAutoencoder(
        input_dim=50,
        latent_dim=8,
        hidden_dims=[32, 16],
        activation='relu',
        dropout_rate=0.1
    )
    
    # Build model
    autoencoder = model.build_autoencoder()
    print(f"Model parameters: {autoencoder.count_params():,}")
    
    # Train model
    training_results = model.train(
        train_data=train_data,
        val_data=val_data,
        epochs=100,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    evaluation_results = model.evaluate(test_data)
    
    print("\n" + "=" * 40)
    print("EVALUATION RESULTS")
    print("=" * 40)
    for metric, value in evaluation_results.items():
        if isinstance(value, float):
            print(f"{metric:25s}: {value:.6f}")
        else:
            print(f"{metric:25s}: {value}")
    print("=" * 40)
    
    # Save model
    model.save_model()
    
    # Plot results
    model.plot_training_history('models/mlp_training_history.png')
    model.plot_reconstruction_examples(test_data, save_path='models/mlp_reconstruction_examples.png')
    
    print("\nTraining completed successfully!")
    print("Model saved to models/ directory")


if __name__ == "__main__":
    main()
