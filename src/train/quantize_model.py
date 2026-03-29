#!/usr/bin/env python3
"""
Model Quantization for TinyML Deployment

Converts trained autoencoder models to TensorFlow Lite format with quantization
for efficient deployment on microcontrollers and edge devices.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import os
import json
from typing import Dict, Tuple, Optional
import tempfile
import shutil

# Import our preprocessing utilities
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from preprocessing import DataPreprocessor


class ModelQuantizer:
    """Handles quantization of trained models for TinyML deployment."""
    
    def __init__(self, model_path: str, preprocessor_path: str):
        """
        Initialize the quantizer.
        
        Args:
            model_path: Path to the trained model (.keras file)
            preprocessor_path: Path to the preprocessor (.pkl file)
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        
        self.load_model_and_preprocessor()
    
    def load_model_and_preprocessor(self):
        """Load the trained model and preprocessor."""
        print(f"Loading model from {self.model_path}")
        self.model = keras.models.load_model(self.model_path)
        
        print(f"Loading preprocessor from {self.preprocessor_path}")
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load_scaler(self.preprocessor_path)
        
        print(f"Model loaded successfully with {self.model.count_params():,} parameters")
    
    def create_representative_dataset(self, data_path: str, n_samples: int = 100):
        """
        Create a representative dataset for quantization.
        
        Args:
            data_path: Path to representative data (.npy file)
            n_samples: Number of samples to use for calibration
            
        Returns:
            Representative dataset generator
        """
        print(f"Loading representative data from {data_path}")
        data = np.load(data_path)
        
        # Use a subset of data for calibration
        if len(data) > n_samples:
            indices = np.random.choice(len(data), n_samples, replace=False)
            data = data[indices]
        
        # Preprocess the data
        data_processed = self.preprocessor.transform(data)
        
        def representative_dataset():
            for i in range(len(data_processed)):
                yield [data_processed[i:i+1].astype(np.float32)]
        
        print(f"Created representative dataset with {len(data_processed)} samples")
        return representative_dataset
    
    def quantize_model_dynamic(self, output_dir: str = 'models') -> str:
        """
        Apply dynamic range quantization to the model.
        
        Args:
            output_dir: Directory to save quantized model
            
        Returns:
            Path to quantized model
        """
        print("Applying dynamic range quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        quantized_tflite_model = converter.convert()
        
        os.makedirs(output_dir, exist_ok=True)
        quantized_path = os.path.join(output_dir, 'mlp_dynamic_quantized.tflite')
        
        with open(quantized_path, 'wb') as f:
            f.write(quantized_tflite_model)
        
        print(f"Dynamic quantized model saved to {quantized_path}")
        
        # Get model size
        original_size = os.path.getsize(self.model_path)
        quantized_size = os.path.getsize(quantized_path)
        compression_ratio = original_size / quantized_size
        
        print(f"Original model size: {original_size:,} bytes")
        print(f"Quantized model size: {quantized_size:,} bytes")
        print(f"Size reduction: {compression_ratio:.2f}x")
        
        return quantized_path
    
    def quantize_model_full_integer(self, data_path: str, output_dir: str = 'models') -> str:
        """
        Apply full integer quantization to the model.
        
        Args:
            data_path: Path to representative data
            output_dir: Directory to save quantized model
            
        Returns:
            Path to quantized model
        """
        print("Applying full integer quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = self.create_representative_dataset(data_path)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        
        quantized_tflite_model = converter.convert()
        
        os.makedirs(output_dir, exist_ok=True)
        quantized_path = os.path.join(output_dir, 'mlp_full_integer_quantized.tflite')
        
        with open(quantized_path, 'wb') as f:
            f.write(quantized_tflite_model)
        
        print(f"Full integer quantized model saved to {quantized_path}")
        
        # Get model size
        original_size = os.path.getsize(self.model_path)
        quantized_size = os.path.getsize(quantized_path)
        compression_ratio = original_size / quantized_size
        
        print(f"Original model size: {original_size:,} bytes")
        print(f"Quantized model size: {quantized_size:,} bytes")
        print(f"Size reduction: {compression_ratio:.2f}x")
        
        return quantized_path
    
    def quantize_model_float16(self, output_dir: str = 'models') -> str:
        """
        Apply float16 quantization to the model.
        
        Args:
            output_dir: Directory to save quantized model
            
        Returns:
            Path to quantized model
        """
        print("Applying float16 quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
        quantized_tflite_model = converter.convert()
        
        os.makedirs(output_dir, exist_ok=True)
        quantized_path = os.path.join(output_dir, 'mlp_float16_quantized.tflite')
        
        with open(quantized_path, 'wb') as f:
            f.write(quantized_tflite_model)
        
        print(f"Float16 quantized model saved to {quantized_path}")
        
        # Get model size
        original_size = os.path.getsize(self.model_path)
        quantized_size = os.path.getsize(quantized_path)
        compression_ratio = original_size / quantized_size
        
        print(f"Original model size: {original_size:,} bytes")
        print(f"Quantized model size: {quantized_size:,} bytes")
        print(f"Size reduction: {compression_ratio:.2f}x")
        
        return quantized_path
    
    def evaluate_quantized_model(self, quantized_path: str, test_data_path: str) -> Dict:
        """
        Evaluate the quantized model performance.
        
        Args:
            quantized_path: Path to quantized model
            test_data_path: Path to test data
            
        Returns:
            Evaluation results
        """
        print(f"Evaluating quantized model: {quantized_path}")
        
        # Load test data
        test_data = np.load(test_data_path)
        test_data_processed = self.preprocessor.transform(test_data)
        
        # Load quantized model
        interpreter = tf.lite.Interpreter(model_path=quantized_path)
        interpreter.allocate_tensors()
        
        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Run inference
        predictions = []
        for i in range(len(test_data_processed)):
            # Prepare input
            input_data = np.expand_dims(test_data_processed[i], axis=0).astype(np.float32)
            
            # Handle different input types for quantized models
            if input_details[0]['dtype'] == np.int8:
                # For integer quantized models, we need to quantize the input
                input_scale, input_zero_point = input_details[0]['quantization']
                input_data = (input_data / input_scale + input_zero_point).astype(np.int8)
            
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            
            # Get output
            output_data = interpreter.get_tensor(output_details[0]['index'])
            
            # Handle different output types for quantized models
            if output_details[0]['dtype'] == np.int8:
                # For integer quantized models, we need to dequantize the output
                output_scale, output_zero_point = output_details[0]['quantization']
                output_data = (output_data.astype(np.float32) - output_zero_point) * output_scale
            
            predictions.append(output_data[0])
        
        predictions = np.array(predictions)
        
        # Inverse transform to original scale
        predictions_original = self.preprocessor.inverse_transform(predictions)
        
        # Calculate metrics
        mse = np.mean((test_data - predictions_original) ** 2)
        mae = np.mean(np.abs(test_data - predictions_original))
        rmse = np.sqrt(mse)
        
        # Calculate percentage error
        mean_value = np.mean(np.abs(test_data))
        mae_percentage = (mae / mean_value) * 100 if mean_value > 0 else 0
        
        results = {
            'model_path': quantized_path,
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'mae_percentage': float(mae_percentage),
            'model_size_bytes': os.path.getsize(quantized_path),
            'input_dtype': str(input_details[0]['dtype']),
            'output_dtype': str(output_details[0]['dtype'])
        }
        
        return results
    
    def compare_quantization_methods(self, test_data_path: str, output_dir: str = 'models') -> Dict:
        """
        Compare different quantization methods.
        
        Args:
            test_data_path: Path to test data
            output_dir: Directory to save models
            
        Returns:
            Comparison results
        """
        print("Comparing quantization methods...")
        
        results = {}
        
        # Original model evaluation
        print("Evaluating original model...")
        original_results = self.evaluate_original_model(test_data_path)
        results['original'] = original_results
        
        # Dynamic range quantization
        dynamic_path = self.quantize_model_dynamic(output_dir)
        dynamic_results = self.evaluate_quantized_model(dynamic_path, test_data_path)
        results['dynamic_quantized'] = dynamic_results
        
        # Full integer quantization
        integer_path = self.quantize_model_full_integer(test_data_path, output_dir)
        integer_results = self.evaluate_quantized_model(integer_path, test_data_path)
        results['full_integer_quantized'] = integer_results
        
        # Float16 quantization
        float16_path = self.quantize_model_float16(output_dir)
        float16_results = self.evaluate_quantized_model(float16_path, test_data_path)
        results['float16_quantized'] = float16_results
        
        # Save comparison results
        comparison_path = os.path.join(output_dir, 'quantization_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Print comparison table
        self.print_comparison_table(results)
        
        return results
    
    def evaluate_original_model(self, test_data_path: str) -> Dict:
        """Evaluate the original (non-quantized) model."""
        test_data = np.load(test_data_path)
        test_data_processed = self.preprocessor.transform(test_data)
        
        predictions_processed = self.model.predict(test_data_processed, verbose=0)
        predictions_original = self.preprocessor.inverse_transform(predictions_processed)
        
        mse = np.mean((test_data - predictions_original) ** 2)
        mae = np.mean(np.abs(test_data - predictions_original))
        rmse = np.sqrt(mse)
        
        mean_value = np.mean(np.abs(test_data))
        mae_percentage = (mae / mean_value) * 100 if mean_value > 0 else 0
        
        return {
            'model_path': self.model_path,
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'mae_percentage': float(mae_percentage),
            'model_size_bytes': os.path.getsize(self.model_path),
            'input_dtype': 'float32',
            'output_dtype': 'float32'
        }
    
    def print_comparison_table(self, results: Dict):
        """Print a comparison table of quantization results."""
        print("\n" + "=" * 80)
        print("QUANTIZATION COMPARISON RESULTS")
        print("=" * 80)
        
        print(f"{'Method':<25} {'Size (KB)':<12} {'MSE':<12} {'MAE':<12} {'MAE %':<10}")
        print("-" * 80)
        
        for method, result in results.items():
            size_kb = result['model_size_bytes'] / 1024
            print(f"{method:<25} {size_kb:<12.2f} {result['mse']:<12.6f} "
                  f"{result['mae']:<12.6f} {result['mae_percentage']:<10.4f}")
        
        print("=" * 80)
    
    def generate_c_array(self, quantized_path: str, output_dir: str = 'models'):
        """
        Generate C array from quantized model for MCU deployment.
        
        Args:
            quantized_path: Path to quantized model
            output_dir: Directory to save C array
        """
        print(f"Generating C array from {quantized_path}")
        
        # Read quantized model
        with open(quantized_path, 'rb') as f:
            model_data = f.read()
        
        # Convert to C array
        model_name = os.path.splitext(os.path.basename(quantized_path))[0]
        c_array_content = []
        c_array_content.append(f"// Auto-generated C array for {model_name}")
        c_array_content.append(f"// Model size: {len(model_data)} bytes")
        c_array_content.append("")
        c_array_content.append(f"const unsigned char {model_name}[] = {{")
        
        # Convert bytes to C array format
        for i in range(0, len(model_data), 16):
            chunk = model_data[i:i+16]
            hex_values = [f"0x{byte:02x}" for byte in chunk]
            c_array_content.append(f"    {', '.join(hex_values)},")
        
        # Remove trailing comma
        c_array_content[-1] = c_array_content[-1].rstrip(',')
        
        c_array_content.append("};")
        c_array_content.append("")
        c_array_content.append(f"const unsigned int {model_name}_len = {len(model_data)};")
        
        # Save C array
        os.makedirs(output_dir, exist_ok=True)
        c_array_path = os.path.join(output_dir, f"{model_name}.c")
        
        with open(c_array_path, 'w') as f:
            f.write('\n'.join(c_array_content))
        
        print(f"C array saved to {c_array_path}")
        
        # Also create header file
        header_content = []
        header_content.append(f"// Auto-generated header for {model_name}")
        header_content.append("#ifndef MODEL_H")
        header_content.append("#define MODEL_H")
        header_content.append("")
        header_content.append(f"extern const unsigned char {model_name}[];")
        header_content.append(f"extern const unsigned int {model_name}_len;")
        header_content.append("")
        header_content.append("#endif // MODEL_H")
        
        header_path = os.path.join(output_dir, f"{model_name}.h")
        with open(header_path, 'w') as f:
            f.write('\n'.join(header_content))
        
        print(f"Header file saved to {header_path}")
        
        return c_array_path, header_path


def main():
    """Main quantization function."""
    print("=" * 60)
    print("Model Quantization - TinyML Semantic Compression")
    print("=" * 60)
    
    # Initialize quantizer
    quantizer = ModelQuantizer(
        model_path='models/mlp_autoencoder.keras',
        preprocessor_path='models/mlp_preprocessor.pkl'
    )
    
    # Compare quantization methods
    results = quantizer.compare_quantization_methods(
        test_data_path='data/test_data.npy',
        output_dir='models'
    )
    
    # Generate C arrays for best quantized model
    # Choose the model with best balance of size and accuracy
    best_model_path = 'models/mlp_dynamic_quantized.tflite'
    c_array_path, header_path = quantizer.generate_c_array(best_model_path)
    
    print("\n" + "=" * 60)
    print("Quantization completed successfully!")
    print("Files saved in models/ directory")
    print("=" * 60)


if __name__ == "__main__":
    main()
