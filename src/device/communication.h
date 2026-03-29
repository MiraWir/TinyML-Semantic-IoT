/*
 * Communication Header for NB-IoT Implementation
 * 
 * Handles NB-IoT communication for sending compressed sensor data.
 * Supports CoAP protocol and efficient data transmission.
 */

#ifndef COMMUNICATION_H
#define COMMUNICATION_H

#include <Arduino.h>

// Communication constants
#define NB_IOT_BAUD_RATE 9600
#define COAP_PORT 5683
#define MAX_PAYLOAD_SIZE 256
#define RETRY_COUNT 3
#define TIMEOUT_MS 5000

// Message types
#define MSG_TYPE_SENSOR_DATA 1
#define MSG_TYPE_HEARTBEAT 2
#define MSG_TYPE_ERROR 3

class NB_IoT_Client {
public:
    // Constructor
    NB_IoT_Client();
    
    // Initialization
    bool init();
    
    // Main communication functions
    bool send_data(const char* payload, int length);
    bool send_heartbeat();
    bool connect();
    bool disconnect();
    
    // Status functions
    bool is_connected();
    int get_signal_strength();
    int get_battery_level();
    
    // Configuration
    void set_server(const char* server_ip, int port);
    void set_device_id(const char* device_id);
    
private:
    // Connection state
    bool connected;
    char server_ip[16];
    int server_port;
    char device_id[32];
    
    // Hardware interface
    HardwareSerial* nb_serial;
    
    // Internal functions
    bool send_coap_message(const char* payload, int length);
    bool wait_for_response(int timeout_ms);
    void send_at_command(const char* command);
    bool check_response(const char* expected);
    
    // Message formatting
    int format_coap_payload(const char* data, char* formatted, int max_len);
    int calculate_checksum(const char* data, int length);
};

// Utility functions
void print_hex(const char* data, int length);
bool validate_ip_address(const char* ip);

#endif // COMMUNICATION_H
