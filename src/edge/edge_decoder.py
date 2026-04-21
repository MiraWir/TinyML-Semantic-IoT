#!/usr/bin/env python3
"""
Edge Server Decoder for TinyML Semantic Compression

Receives compressed sensor data from NB-IoT devices and reconstructs
the original sensor readings using the decoder model.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import socket
import threading
import json
import time
from datetime import datetime
import pickle
import os
from typing import Dict, List, Tuple, Optional
import logging

# Import our preprocessing utilities
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from preprocessing import DataPreprocessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/edge_decoder.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EdgeDecoder:
    """Edge server decoder for reconstructing compressed sensor data."""
    
    def __init__(self, 
                 model_path: str = 'models/mlp_decoder.keras',
                 preprocessor_path: str = 'models/mlp_preprocessor.pkl',
                 host: str = '0.0.0.0',
                 port: int = 5683):
        """
        Initialize the edge decoder.
        
        Args:
            model_path: Path to the decoder model
            preprocessor_path: Path to the preprocessor
            host: Server host address
            port: Server port
        """
        self.host = host
        self.port = port
        self.server_socket = None
        self.running = False
        
        # Load model and preprocessor
        self.load_model(model_path, preprocessor_path)
        
        # Data storage
        self.reconstructed_data = []
        self.device_data = {}
        self.statistics = {
            'total_packets': 0,
            'successful_decodes': 0,
            'failed_decodes': 0,
            'start_time': datetime.now()
        }
        
        # Create logs directory
        os.makedirs('logs', exist_ok=True)
        os.makedirs('data/edge_output', exist_ok=True)
    
    def load_model(self, model_path: str, preprocessor_path: str):
        """Load the decoder model and preprocessor."""
        try:
            logger.info(f"Loading decoder model from {model_path}")
            self.decoder = keras.models.load_model(model_path)
            
            logger.info(f"Loading preprocessor from {preprocessor_path}")
            self.preprocessor = DataPreprocessor()
            self.preprocessor.load_scaler(preprocessor_path)
            
            logger.info(f"Model loaded successfully with {self.decoder.count_params():,} parameters")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def start_server(self):
        """Start the edge server."""
        try:
            # Create socket
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.server_socket.bind((self.host, self.port))
            
            logger.info(f"Edge decoder server started on {self.host}:{self.port}")
            self.running = True
            
            # Start server loop in separate thread
            server_thread = threading.Thread(target=self.server_loop)
            server_thread.daemon = True
            server_thread.start()
            
            # Start statistics reporting
            stats_thread = threading.Thread(target=self.report_statistics)
            stats_thread.daemon = True
            stats_thread.start()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to start server: {e}")
            return False
    
    def stop_server(self):
        """Stop the edge server."""
        self.running = False
        if self.server_socket:
            self.server_socket.close()
        logger.info("Edge decoder server stopped")
    
    def server_loop(self):
        """Main server loop for receiving data."""
        while self.running:
            try:
                # Receive data
                data, addr = self.server_socket.recvfrom(1024)
                
                # Process received data
                self.process_received_data(data, addr)
                
            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"Error in server loop: {e}")
                continue
    
    def process_received_data(self, data: bytes, addr: Tuple[str, int]):
        """Process received data from NB-IoT device."""
        try:
            # Decode data (assuming UTF-8 text format)
            message = data.decode('utf-8')
            logger.info(f"Received data from {addr[0]}:{addr[1]}: {message}")
            
            # Parse message
            parsed_data = self.parse_sensor_message(message)
            
            if parsed_data:
                # Reconstruct sensor data
                reconstructed = self.reconstruct_sensor_data(parsed_data['latent_vector'])
                
                # Store results
                self.store_reconstructed_data(
                    device_id=parsed_data['device_id'],
                    timestamp=parsed_data['timestamp'],
                    original_size=parsed_data.get('original_size', 50),
                    compressed_size=len(parsed_data['latent_vector']) * 4,  # float32 = 4 bytes
                    reconstructed_data=reconstructed,
                    source_addr=addr[0]
                )
                
                self.statistics['successful_decodes'] += 1
                
            else:
                logger.warning(f"Failed to parse message: {message}")
                self.statistics['failed_decodes'] += 1
                
            self.statistics['total_packets'] += 1
            
        except Exception as e:
            logger.error(f"Error processing received data: {e}")
            self.statistics['failed_decodes'] += 1
    
    def parse_sensor_message(self, message: str) -> Optional[Dict]:
        """
        Parse sensor message from device.
        
        Expected format: "device_id,timestamp,latent1,latent2,...,latentN"
        """
        try:
            parts = message.split(',')
            
            if len(parts) < 3:
                return None
            
            # Parse basic fields
            device_id = parts[0]
            timestamp = int(parts[1])
            
            # Parse latent vector
            latent_vector = [float(x) for x in parts[2:2+8]]  # Expect 8 latent values
            
            if len(latent_vector) != 8:
                logger.warning(f"Expected 8 latent values, got {len(latent_vector)}")
                return None
            
            return {
                'device_id': device_id,
                'timestamp': timestamp,
                'latent_vector': latent_vector
            }
            
        except Exception as e:
            logger.error(f"Error parsing message: {e}")
            return None
    
    def reconstruct_sensor_data(self, latent_vector: List[float]) -> np.ndarray:
        """
        Reconstruct sensor data from latent vector.
        
        Args:
            latent_vector: Compressed latent representation
            
        Returns:
            Reconstructed sensor data
        """
        try:
            # Convert to numpy array and add batch dimension
            latent_array = np.array(latent_vector).reshape(1, -1)
            
            # Run decoder
            reconstructed_processed = self.decoder.predict(latent_array, verbose=0)
            
            # Inverse transform to original scale
            reconstructed_original = self.preprocessor.inverse_transform(reconstructed_processed)
            
            return reconstructed_original[0]  # Remove batch dimension
            
        except Exception as e:
            logger.error(f"Error reconstructing data: {e}")
            return np.array([])
    
    def store_reconstructed_data(self, 
                             device_id: str,
                             timestamp: int,
                             original_size: int,
                             compressed_size: int,
                             reconstructed_data: np.ndarray,
                             source_addr: str):
        """Store reconstructed data and update statistics."""
        # Create data record
        record = {
            'device_id': device_id,
            'timestamp': timestamp,
            'datetime': datetime.fromtimestamp(timestamp / 1000.0).isoformat(),
            'original_size': original_size,
            'compressed_size': compressed_size,
            'compression_ratio': original_size / compressed_size,
            'bandwidth_saving': (1 - compressed_size / original_size) * 100,
            'reconstructed_data': reconstructed_data.tolist(),
            'source_address': source_addr
        }
        
        # Store in memory
        self.reconstructed_data.append(record)
        
        # Update device statistics
        if device_id not in self.device_data:
            self.device_data[device_id] = {
                'packet_count': 0,
                'total_compression': 0,
                'last_seen': timestamp
            }
        
        self.device_data[device_id]['packet_count'] += 1
        self.device_data[device_id]['total_compression'] += record['compression_ratio']
        self.device_data[device_id]['last_seen'] = timestamp
        
        # Save to file (append mode)
        self.save_record_to_file(record)
        
        # Log reconstruction info
        logger.info(f"Reconstructed {len(reconstructed_data)} samples for device {device_id}")
        logger.info(f"Compression ratio: {record['compression_ratio']:.2f}x, "
                   f"Bandwidth saving: {record['bandwidth_saving']:.1f}%")
    
    def save_record_to_file(self, record: Dict):
        """Save reconstruction record to file."""
        filename = f"data/edge_output/reconstructed_{record['device_id']}_{datetime.now().strftime('%Y%m%d')}.json"
        
        try:
            with open(filename, 'a') as f:
                f.write(json.dumps(record) + '\n')
        except Exception as e:
            logger.error(f"Failed to save record to file: {e}")
    
    def report_statistics(self):
        """Periodically report server statistics."""
        while self.running:
            try:
                time.sleep(60)  # Report every minute
                
                if self.statistics['total_packets'] > 0:
                    success_rate = (self.statistics['successful_decodes'] / 
                                 self.statistics['total_packets']) * 100
                    
                    avg_compression = 0
                    if self.device_data:
                        total_compression = sum(dev['total_compression'] 
                                          for dev in self.device_data.values())
                        total_packets = sum(dev['packet_count'] 
                                         for dev in self.device_data.values())
                        if total_packets > 0:
                            avg_compression = total_compression / total_packets
                    
                    logger.info("=== Edge Decoder Statistics ===")
                    logger.info(f"Total packets: {self.statistics['total_packets']}")
                    logger.info(f"Success rate: {success_rate:.1f}%")
                    logger.info(f"Average compression: {avg_compression:.2f}x")
                    logger.info(f"Active devices: {len(self.device_data)}")
                    logger.info("================================")
                    
            except Exception as e:
                logger.error(f"Error reporting statistics: {e}")
    
    def get_device_summary(self) -> Dict:
        """Get summary of all devices."""
        summary = {}
        
        for device_id, data in self.device_data.items():
            summary[device_id] = {
                'packet_count': data['packet_count'],
                'avg_compression': data['total_compression'] / data['packet_count'] if data['packet_count'] > 0 else 0,
                'last_seen': data['last_seen'],
                'last_seen_datetime': datetime.fromtimestamp(data['last_seen'] / 1000.0).isoformat()
            }
        
        return summary
    
    def export_reconstructed_data(self, filename: str = None):
        """Export all reconstructed data to CSV file."""
        if not filename:
            filename = f"data/edge_output/reconstructed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        try:
            with open(filename, 'w') as f:
                # Write header
                f.write("device_id,timestamp,datetime,original_size,compressed_size,"
                        "compression_ratio,bandwidth_saving,source_address\n")
                
                # Write data
                for record in self.reconstructed_data:
                    f.write(f"{record['device_id']},{record['timestamp']},"
                           f"{record['datetime']},{record['original_size']},"
                           f"{record['compressed_size']},{record['compression_ratio']:.2f},"
                           f"{record['bandwidth_saving']:.1f},{record['source_address']}\n")
            
            logger.info(f"Exported {len(self.reconstructed_data)} records to {filename}")
            
        except Exception as e:
            logger.error(f"Failed to export data: {e}")


class CoAPServer:
    """Simple CoAP server implementation for receiving sensor data."""
    
    def __init__(self, decoder: EdgeDecoder):
        self.decoder = decoder
        self.coap_port = 5683
    
    def handle_coap_request(self, data: bytes, addr: Tuple[str, int]):
        """Handle CoAP request."""
        # Simple CoAP parsing (simplified)
        # In production, use a proper CoAP library
        
        try:
            # Parse CoAP message (basic)
            if len(data) < 4:
                return
            
            # CoAP header (simplified)
            version = (data[0] >> 6) & 0x03
            msg_type = (data[0] >> 4) & 0x03
            token_len = data[0] & 0x0F
            
            # Check if it's a POST request with sensor data
            if msg_type == 0:  # Confirmable message
                # Extract payload (skip CoAP header)
                payload = data[4 + token_len:]
                
                # Process as sensor data
                self.decoder.process_received_data(payload, addr)
                
        except Exception as e:
            logger.error(f"Error handling CoAP request: {e}")


def main():
    """Main function to start the edge decoder server."""
    print("=" * 60)
    print("Edge Decoder Server - TinyML Semantic Compression")
    print("=" * 60)
    
    # Initialize edge decoder
    decoder = EdgeDecoder(
        model_path='models/mlp_decoder.keras',
        preprocessor_path='models/mlp_preprocessor.pkl',
        host='0.0.0.0',
        port=5683
    )
    
    # Start server
    if decoder.start_server():
        print("Edge decoder server is running...")
        print("Press Ctrl+C to stop the server")
        
        try:
            # Keep server running
            while True:
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\nShutting down server...")
            decoder.stop_server()
            
            # Export final data
            decoder.export_reconstructed_data()
            
            # Print final statistics
            print("\n" + "=" * 40)
            print("FINAL STATISTICS")
            print("=" * 40)
            
            stats = decoder.statistics
            print(f"Total packets processed: {stats['total_packets']}")
            print(f"Successful decodes: {stats['successful_decodes']}")
            print(f"Failed decodes: {stats['failed_decodes']}")
            
            if stats['total_packets'] > 0:
                success_rate = (stats['successful_decodes'] / stats['total_packets']) * 100
                print(f"Success rate: {success_rate:.1f}%")
            
            print(f"Active devices: {len(decoder.device_data)}")
            
            # Device summary
            device_summary = decoder.get_device_summary()
            for device_id, device_stats in device_summary.items():
                print(f"\nDevice {device_id}:")
                print(f"  Packets: {device_stats['packet_count']}")
                print(f"  Avg compression: {device_stats['avg_compression']:.2f}x")
                print(f"  Last seen: {device_stats['last_seen_datetime']}")
            
            print("=" * 40)
    else:
        print("Failed to start edge decoder server")


if __name__ == "__main__":
    main()
