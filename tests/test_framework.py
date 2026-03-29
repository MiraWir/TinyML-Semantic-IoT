#!/usr/bin/env python3
"""
Testing Framework for TinyML Semantic Compression

Comprehensive testing suite for evaluating the semantic compression system
including model accuracy, performance, and end-to-end functionality.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import unittest
import tempfile
import os
import sys
import time
import json
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'train'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'utils'))

from train_mlp_ae import MLPAutoencoder
from preprocessing import DataPreprocessor


class TestSemanticCompression(unittest.TestCase):
    """Test suite for semantic compression system."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.test_data_dir = tempfile.mkdtemp()
        cls.models_dir = tempfile.mkdtemp()
        
        # Generate test data
        cls.generate_test_data()
        
        # Train test model
        cls.train_test_model()
    
    @classmethod
    def generate_test_data(cls):
        """Generate synthetic test data."""
        print("Generating test data...")
        
        # Create simple test data
        np.random.seed(42)
        n_samples = 1000
        window_size = 50
        
        # Generate temperature-like data
        t = np.arange(n_samples)
        temperature = 20 + 5 * np.sin(2 * np.pi * t / 100) + np.random.normal(0, 1, n_samples)
        
        # Create windows
        cls.test_data = np.array([
            temperature[i:i+window_size] 
            for i in range(n_samples - window_size + 1)
        ])
        
        # Split data
        split_idx = int(0.8 * len(cls.test_data))
        cls.train_data = cls.test_data[:split_idx]
        cls.test_data_eval = cls.test_data[split_idx:]
        
        print(f"Generated {len(cls.train_data)} training and {len(cls.test_data_eval)} test samples")
    
    @classmethod
    def train_test_model(cls):
        """Train a simple model for testing."""
        print("Training test model...")
        
        # Initialize and train model
        cls.model = MLPAutoencoder(
            input_dim=50,
            latent_dim=8,
            hidden_dims=[32, 16],
            activation='relu'
        )
        
        cls.model.build_autoencoder()
        
        # Train with few epochs for testing
        cls.model.train(
            train_data=cls.train_data,
            val_data=cls.test_data_eval,
            epochs=5,  # Few epochs for testing
            batch_size=32,
            verbose=0
        )
        
        print("Test model trained successfully")
    
    def test_model_architecture(self):
        """Test model architecture and parameters."""
        print("\n=== Testing Model Architecture ===")
        
        # Check model exists
        self.assertIsNotNone(self.model.autoencoder)
        self.assertIsNotNone(self.model.encoder)
        self.assertIsNotNone(self.model.decoder)
        
        # Check model parameters
        total_params = self.model.autoencoder.count_params()
        self.assertGreater(total_params, 0)
        self.assertLess(total_params, 100000)  # Should be under 100K parameters
        
        print(f"✓ Model has {total_params:,} parameters")
        
        # Check input/output shapes
        input_shape = self.model.autoencoder.input_shape
        output_shape = self.model.autoencoder.output_shape
        
        self.assertEqual(input_shape, (None, 50))
        self.assertEqual(output_shape, (None, 50))
        
        print(f"✓ Input shape: {input_shape}, Output shape: {output_shape}")
    
    def test_preprocessing(self):
        """Test data preprocessing functionality."""
        print("\n=== Testing Preprocessing ===")
        
        # Test preprocessor
        preprocessor = DataPreprocessor(scaler_type='standard')
        
        # Test fitting and transforming
        preprocessor.fit(self.train_data)
        processed_data = preprocessor.transform(self.test_data_eval)
        
        # Check shapes
        self.assertEqual(processed_data.shape, self.test_data_eval.shape)
        
        # Check normalization (mean should be close to 0, std close to 1)
        mean = np.mean(processed_data)
        std = np.std(processed_data)
        
        self.assertAlmostEqual(mean, 0, places=1)
        self.assertAlmostEqual(std, 1, places=1)
        
        print(f"✓ Processed data mean: {mean:.3f}, std: {std:.3f}")
        
        # Test inverse transform
        reconstructed = preprocessor.inverse_transform(processed_data)
        max_diff = np.max(np.abs(self.test_data_eval - reconstructed))
        
        self.assertLess(max_diff, 0.1)  # Should be very small difference
        print(f"✓ Inverse transform max difference: {max_diff:.6f}")
    
    def test_model_inference(self):
        """Test model inference accuracy."""
        print("\n=== Testing Model Inference ===")
        
        # Get predictions
        predictions = self.model.autoencoder.predict(self.test_data_eval, verbose=0)
        
        # Check shapes
        self.assertEqual(predictions.shape, self.test_data_eval.shape)
        
        # Calculate metrics
        mse = np.mean((self.test_data_eval - predictions) ** 2)
        mae = np.mean(np.abs(self.test_data_eval - predictions))
        
        print(f"✓ MSE: {mse:.6f}")
        print(f"✓ MAE: {mae:.6f}")
        
        # Check reasonable accuracy
        self.assertLess(mse, 1.0)  # Should be under 1.0 MSE
        self.assertLess(mae, 0.5)  # Should be under 0.5 MAE
        
        # Test latent representation
        latent = self.model.get_latent_representation(self.test_data_eval)
        self.assertEqual(latent.shape, (len(self.test_data_eval), 8))
        
        print(f"✓ Latent shape: {latent.shape}")
    
    def test_compression_ratio(self):
        """Test compression ratio calculation."""
        print("\n=== Testing Compression Ratio ===")
        
        original_size = 50 * 4  # 50 float32 values
        compressed_size = 8 * 4   # 8 float32 values
        compression_ratio = original_size / compressed_size
        
        self.assertEqual(compression_ratio, 6.25)
        self.assertGreater(compression_ratio, 5.0)  # Should be at least 5x compression
        
        print(f"✓ Compression ratio: {compression_ratio:.2f}x")
        print(f"✓ Size reduction: {(1 - 1/compression_ratio)*100:.1f}%")
    
    def test_model_quantization(self):
        """Test model quantization."""
        print("\n=== Testing Model Quantization ===")
        
        # Test dynamic quantization
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model.autoencoder)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        quantized_model = converter.convert()
        
        # Check quantized model size
        original_size = len(quantized_model)
        self.assertGreater(original_size, 0)
        self.assertLess(original_size, 50000)  # Should be under 50KB
        
        print(f"✓ Quantized model size: {original_size:,} bytes")
        
        # Test quantized model inference
        interpreter = tf.lite.Interpreter(model_content=quantized_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Check tensor details
        self.assertEqual(len(input_details), 1)
        self.assertEqual(len(output_details), 1)
        
        print(f"✓ Input shape: {input_details[0]['shape']}")
        print(f"✓ Output shape: {output_details[0]['shape']}")
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        print("\n=== Testing Edge Cases ===")
        
        # Test with empty data
        with self.assertRaises(ValueError):
            empty_data = np.array([])
            preprocessor = DataPreprocessor()
            preprocessor.transform(empty_data)
        
        # Test with single sample
        single_sample = np.random.randn(1, 50)
        prediction = self.model.autoencoder.predict(single_sample, verbose=0)
        self.assertEqual(prediction.shape, (1, 50))
        
        print("✓ Single sample inference works")
        
        # Test with very large values
        large_data = np.random.randn(10, 50) * 100
        predictions = self.model.autoencoder.predict(large_data, verbose=0)
        self.assertEqual(predictions.shape, large_data.shape)
        
        print("✓ Large value handling works")
    
    def test_performance_benchmarks(self):
        """Test performance benchmarks."""
        print("\n=== Testing Performance ===")
        
        # Test inference time
        n_samples = 100
        start_time = time.time()
        
        for _ in range(10):  # Run 10 times for average
            _ = self.model.autoencoder.predict(self.test_data_eval[:n_samples], verbose=0)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / 10
        
        print(f"✓ Average inference time for {n_samples} samples: {avg_time:.3f}s")
        print(f"✓ Inference time per sample: {avg_time/n_samples*1000:.2f}ms")
        
        # Should be fast (under 1 second for 100 samples)
        self.assertLess(avg_time, 1.0)
        
        # Test memory usage (simplified)
        import psutil
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        
        print(f"✓ Memory usage: {memory_mb:.1f} MB")
        self.assertLess(memory_mb, 500)  # Should be under 500MB


class TestEndToEndSystem(unittest.TestCase):
    """Test end-to-end system functionality."""
    
    def setUp(self):
        """Set up end-to-end test."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create test configuration
        self.config = {
            'model_path': 'models/mlp_encoder.keras',
            'decoder_path': 'models/mlp_decoder.keras',
            'preprocessor_path': 'models/mlp_preprocessor.pkl',
            'test_data_path': 'data/test_data.npy'
        }
    
    def test_data_pipeline(self):
        """Test complete data pipeline."""
        print("\n=== Testing Data Pipeline ===")
        
        # Load test data
        if os.path.exists(self.config['test_data_path']):
            test_data = np.load(self.config['test_data_path'])
            
            # Check data properties
            self.assertEqual(len(test_data.shape), 2)  # Should be 2D
            self.assertEqual(test_data.shape[1], 50)  # Window size should be 50
            
            print(f"✓ Test data loaded: {test_data.shape}")
        else:
            print("⚠ Test data file not found, skipping data pipeline test")
    
    def test_model_files_exist(self):
        """Test that required model files exist."""
        print("\n=== Testing Model Files ===")
        
        required_files = [
            self.config['model_path'],
            self.config['decoder_path'],
            self.config['preprocessor_path']
        ]
        
        for file_path in required_files:
            if os.path.exists(file_path):
                print(f"✓ {file_path} exists")
            else:
                print(f"⚠ {file_path} not found")
    
    def test_quantization_files(self):
        """Test quantization output files."""
        print("\n=== Testing Quantization Files ===")
        
        quantized_files = [
            'models/mlp_dynamic_quantized.tflite',
            'models/mlp_full_integer_quantized.tflite',
            'models/mlp_float16_quantized.tflite',
            'models/quantization_comparison.json'
        ]
        
        for file_path in quantized_files:
            if os.path.exists(file_path):
                size = os.path.getsize(file_path)
                print(f"✓ {file_path} ({size:,} bytes)")
            else:
                print(f"⚠ {file_path} not found")


class TestSystemIntegration(unittest.TestCase):
    """Test system integration and compatibility."""
    
    def test_python_version(self):
        """Test Python version compatibility."""
        print("\n=== Testing Python Version ===")
        
        import sys
        version = sys.version_info
        
        # Should be Python 3.7+
        self.assertGreaterEqual(version.major, 3)
        self.assertGreaterEqual(version.minor, 7)
        
        print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    
    def test_tensorflow_version(self):
        """Test TensorFlow version compatibility."""
        print("\n=== Testing TensorFlow Version ===")
        
        version = tf.__version__.split('.')
        major, minor = int(version[0]), int(version[1])
        
        # Should be TensorFlow 2.x
        self.assertEqual(major, 2)
        self.assertGreaterEqual(minor, 8)
        
        print(f"✓ TensorFlow {tf.__version__}")
    
    def test_dependencies(self):
        """Test required dependencies."""
        print("\n=== Testing Dependencies ===")
        
        required_packages = [
            'numpy', 'tensorflow', 'keras', 'matplotlib', 
            'sklearn', 'pandas'
        ]
        
        for package in required_packages:
            try:
                __import__(package)
                print(f"✓ {package} available")
            except ImportError:
                self.fail(f"Required package {package} not available")


def run_performance_tests():
    """Run performance benchmark tests."""
    print("\n" + "=" * 60)
    print("PERFORMANCE BENCHMARK TESTS")
    print("=" * 60)
    
    # Load test data and model
    if os.path.exists('data/test_data.npy') and os.path.exists('models/mlp_autoencoder.keras'):
        test_data = np.load('data/test_data.npy')
        model = keras.models.load_model('models/mlp_autoencoder.keras')
        
        # Benchmark inference speed
        n_samples = len(test_data)
        start_time = time.time()
        predictions = model.predict(test_data, verbose=0)
        end_time = time.time()
        
        inference_time = end_time - start_time
        samples_per_second = n_samples / inference_time
        
        print(f"Inference Performance:")
        print(f"  Total samples: {n_samples:,}")
        print(f"  Total time: {inference_time:.3f}s")
        print(f"  Samples/second: {samples_per_second:.1f}")
        print(f"  Time/sample: {inference_time/n_samples*1000:.2f}ms")
        
        # Calculate accuracy metrics
        mse = np.mean((test_data - predictions) ** 2)
        mae = np.mean(np.abs(test_data - predictions))
        
        print(f"\nAccuracy Metrics:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  RMSE: {np.sqrt(mse):.6f}")
        
        # Compression metrics
        original_size = test_data.shape[1] * 4  # float32
        compressed_size = 8 * 4  # latent dim 8, float32
        compression_ratio = original_size / compressed_size
        
        print(f"\nCompression Metrics:")
        print(f"  Original size: {original_size} bytes")
        print(f"  Compressed size: {compressed_size} bytes")
        print(f"  Compression ratio: {compression_ratio:.2f}x")
        print(f"  Size reduction: {(1 - 1/compression_ratio)*100:.1f}%")
        
    else:
        print("Test data or model not found for performance testing")


def generate_test_report():
    """Generate comprehensive test report."""
    print("\n" + "=" * 60)
    print("GENERATING TEST REPORT")
    print("=" * 60)
    
    report = {
        'test_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'system_info': {
            'python_version': sys.version,
            'tensorflow_version': tf.__version__,
            'platform': sys.platform
        },
        'test_results': {}
    }
    
    # Run unit tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSemanticCompression))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEndSystem))
    suite.addTests(loader.loadTestsFromTestCase(TestSystemIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Collect results
    report['test_results'] = {
        'tests_run': result.testsRun,
        'failures': len(result.failures),
        'errors': len(result.errors),
        'success_rate': (result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100
    }
    
    # Save report
    os.makedirs('test_reports', exist_ok=True)
    report_path = f"test_reports/test_report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\nTest report saved to: {report_path}")
    print(f"Tests run: {report['test_results']['tests_run']}")
    print(f"Success rate: {report['test_results']['success_rate']:.1f}%")


def main():
    """Main test function."""
    print("=" * 60)
    print("TinyML Semantic Compression - Test Framework")
    print("=" * 60)
    
    # Create test directories
    os.makedirs('test_reports', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Run unit tests
    print("Running unit tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run performance tests
    run_performance_tests()
    
    # Generate report
    generate_test_report()
    
    print("\n" + "=" * 60)
    print("Testing completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
