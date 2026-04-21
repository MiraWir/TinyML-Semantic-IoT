/*
 * MCU Encoder Implementation for TinyML Semantic Compression
 * 
 * This implementation runs on microcontrollers (Arduino, ESP32, etc.)
 * and encodes sensor data using the quantized autoencoder model.
 * 
 * Features:
 * - TensorFlow Lite Micro inference
 * - Efficient memory usage
 * - NB-IoT communication support
 * - Real-time sensor data processing
 */

#include <Arduino.h>
#include <TensorFlowLite.h>
#include "mlp_dynamic_quantized.h"
#include "preprocessor.h"
#include "communication.h"

// Configuration constants
#define WINDOW_SIZE 50
#define LATENT_DIM 8
#define SAMPLE_RATE_MS 5000  // 5 seconds between samples
#define SENSOR_PIN A0
#define LED_PIN 13

// Global variables
tensorflow::MicroMutableOpResolver<6> resolver;
tensorflow::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Memory allocation for model
constexpr int kTensorPoolSize = 16 * 1024;  // 16KB tensor arena
uint8_t tensor_arena[kTensorPoolSize];

// Data buffers
float sensor_window[WINDOW_SIZE];
float latent_vector[LATENT_DIM];
int current_index = 0;
bool window_ready = false;

// Preprocessor state
Preprocessor preprocessor;

// Communication state
NB_IoT_Client nb_client;

void setup() {
    Serial.begin(115200);
    while (!Serial);
    
    pinMode(LED_PIN, OUTPUT);
    pinMode(SENSOR_PIN, INPUT);
    
    Serial.println("=== TinyML Semantic Compression - MCU Encoder ===");
    Serial.println("Initializing...");
    
    // Initialize TensorFlow Lite
    setup_tensorflow_lite();
    
    // Initialize preprocessor
    preprocessor.init();
    
    // Initialize communication
    setup_communication();
    
    // Clear sensor window
    memset(sensor_window, 0, sizeof(sensor_window));
    
    Serial.println("Initialization complete!");
    Serial.println("Starting sensor data collection...");
    
    digitalWrite(LED_PIN, HIGH);
}

void setup_tensorflow_lite() {
    Serial.println("Setting up TensorFlow Lite...");
    
    // Add operations to resolver
    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddReshape();
    resolver.AddSoftmax();
    resolver.AddDequantize();
    resolver.AddQuantize();
    
    // Build interpreter
    static tensorflow::MicroInterpreter static_interpreter(
        tflite::GetModel(mlp_dynamic_quantized),
        resolver,
        tensor_arena,
        kTensorPoolSize);
    interpreter = &static_interpreter;
    
    // Allocate tensors
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        Serial.println("Failed to allocate tensors!");
        return;
    }
    
    // Get pointers to input/output tensors
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);
    
    Serial.print("Input tensor size: ");
    Serial.println(input_tensor->bytes);
    Serial.print("Output tensor size: ");
    Serial.println(output_tensor->bytes);
    
    Serial.println("TensorFlow Lite setup complete!");
}

void setup_communication() {
    Serial.println("Setting up NB-IoT communication...");
    
    if (nb_client.init()) {
        Serial.println("NB-IoT module initialized successfully");
    } else {
        Serial.println("Failed to initialize NB-IoT module");
    }
}

void loop() {
    // Read sensor data
    float sensor_value = read_sensor();
    
    // Add to window
    sensor_window[current_index] = sensor_value;
    current_index++;
    
    // Check if window is complete
    if (current_index >= WINDOW_SIZE) {
        current_index = 0;
        window_ready = true;
    }
    
    // Process window when ready
    if (window_ready) {
        process_sensor_window();
        window_ready = false;
    }
    
    // Blink LED to show activity
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    
    delay(SAMPLE_RATE_MS);
}

float read_sensor() {
    // Simulate temperature sensor reading
    // In real implementation, this would read from actual sensor
    int raw_value = analogRead(SENSOR_PIN);
    float voltage = raw_value * (3.3 / 1023.0);
    
    // Convert to temperature (simplified)
    float temperature = voltage * 10.0;  // Rough conversion
    
    // Add some realistic noise
    temperature += random(-100, 100) / 1000.0;
    
    return temperature;
}

void process_sensor_window() {
    Serial.println("Processing sensor window...");
    
    // Preprocess the data
    float processed_window[WINDOW_SIZE];
    preprocessor.normalize(sensor_window, processed_window, WINDOW_SIZE);
    
    // Quantize input for model
    int8_t quantized_input[WINDOW_SIZE];
    quantize_input(processed_window, quantized_input);
    
    // Run inference
    if (run_inference(quantized_input)) {
        // Send compressed data
        send_compressed_data();
        
        Serial.print("Latent vector: ");
        for (int i = 0; i < LATENT_DIM; i++) {
            Serial.print(latent_vector[i], 4);
            if (i < LATENT_DIM - 1) Serial.print(", ");
        }
        Serial.println();
    } else {
        Serial.println("Inference failed!");
    }
}

void quantize_input(float* input, int8_t* quantized) {
    // Get quantization parameters
    float input_scale = input_tensor->params.scale;
    int input_zero_point = input_tensor->params.zero_point;
    
    // Quantize each element
    for (int i = 0; i < WINDOW_SIZE; i++) {
        quantized[i] = static_cast<int8_t>(
            input[i] / input_scale + input_zero_point + 0.5f);
    }
}

bool run_inference(int8_t* quantized_input) {
    // Copy quantized input to tensor
    int8_t* input_buffer = input_tensor->data.int8;
    memcpy(input_buffer, quantized_input, sizeof(int8_t) * WINDOW_SIZE);
    
    // Run inference
    TfLiteStatus invoke_status = interpreter->Invoke();
    
    if (invoke_status != kTfLiteOk) {
        Serial.println("Inference failed!");
        return false;
    }
    
    // Dequantize output
    dequantize_output();
    
    return true;
}

void dequantize_output() {
    // Get quantization parameters
    float output_scale = output_tensor->params.scale;
    int output_zero_point = output_tensor->params.zero_point;
    
    // Dequantize output
    int8_t* output_buffer = output_tensor->data.int8;
    for (int i = 0; i < LATENT_DIM; i++) {
        latent_vector[i] = (output_buffer[i] - output_zero_point) * output_scale;
    }
}

void send_compressed_data() {
    // Create message payload
    char payload[128];
    int payload_len = 0;
    
    // Format: device_id,timestamp,latent1,latent2,...,latentN
    payload_len += sprintf(payload + payload_len, "DEV001,%lu", millis());
    
    for (int i = 0; i < LATENT_DIM; i++) {
        payload_len += sprintf(payload + payload_len, ",%.3f", latent_vector[i]);
    }
    
    // Send via NB-IoT
    if (nb_client.send_data(payload, payload_len)) {
        Serial.println("Data sent successfully");
    } else {
        Serial.println("Failed to send data");
    }
    
    // Also send via serial for debugging
    Serial.print("Payload: ");
    Serial.println(payload);
}

// Preprocessor class implementation
void Preprocessor::init() {
    // Initialize with default parameters
    mean = 20.0;  // Default temperature mean
    std = 5.0;     // Default temperature std
}

void Preprocessor::normalize(float* input, float* output, int length) {
    for (int i = 0; i < length; i++) {
        output[i] = (input[i] - mean) / std;
    }
}

void Preprocessor::set_parameters(float new_mean, float new_std) {
    mean = new_mean;
    std = new_std;
}

// NB-IoT Client class implementation
bool NB_IoT_Client::init() {
    Serial.println("Initializing NB-IoT client...");
    
    // In real implementation, this would initialize the NB-IoT module
    // For simulation, we'll just return true
    
    // Simulate initialization delay
    delay(2000);
    
    Serial.println("NB-IoT client ready");
    return true;
}

bool NB_IoT_Client::send_data(const char* payload, int length) {
    Serial.print("Sending NB-IoT data (");
    Serial.print(length);
    Serial.print(" bytes): ");
    Serial.println(payload);
    
    // In real implementation, this would send data over NB-IoT
    // For simulation, we'll just print the data
    
    // Simulate transmission delay
    delay(100);
    
    return true;
}

// Utility functions
void print_memory_usage() {
    Serial.print("Free heap: ");
    Serial.print(freeMemory());
    Serial.println(" bytes");
}

void print_model_info() {
    Serial.println("=== Model Information ===");
    Serial.print("Model size: ");
    Serial.print(sizeof(mlp_dynamic_quantized));
    Serial.println(" bytes");
    Serial.print("Input dimensions: ");
    Serial.print(input_tensor->dims->data[0]);
    Serial.print(" x ");
    Serial.println(input_tensor->dims->data[1]);
    Serial.print("Output dimensions: ");
    Serial.print(output_tensor->dims->data[0]);
    Serial.print(" x ");
    Serial.println(output_tensor->dims->data[1]);
    Serial.println("========================");
}

// Error handling
void on_error(const char* error_msg) {
    Serial.print("ERROR: ");
    Serial.println(error_msg);
    
    // Blink LED rapidly to indicate error
    for (int i = 0; i < 10; i++) {
        digitalWrite(LED_PIN, HIGH);
        delay(100);
        digitalWrite(LED_PIN, LOW);
        delay(100);
    }
}

// Performance monitoring
unsigned long inference_start_time = 0;
unsigned long inference_end_time = 0;

void start_inference_timer() {
    inference_start_time = micros();
}

void end_inference_timer() {
    inference_end_time = micros();
    unsigned long inference_time = inference_end_time - inference_start_time;
    
    Serial.print("Inference time: ");
    Serial.print(inference_time);
    Serial.println(" microseconds");
}

// Main function for testing
void test_encoder() {
    Serial.println("=== Testing Encoder ===");
    
    // Create test data
    float test_window[WINDOW_SIZE];
    for (int i = 0; i < WINDOW_SIZE; i++) {
        test_window[i] = 20.0 + sin(i * 0.1) * 5.0;  // Sine wave
    }
    
    // Process test window
    memcpy(sensor_window, test_window, sizeof(test_window));
    process_sensor_window();
    
    Serial.println("Test complete!");
}
