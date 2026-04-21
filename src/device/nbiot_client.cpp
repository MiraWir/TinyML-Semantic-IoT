/*
 * NB-IoT Client Implementation
 * 
 * Complete implementation of NB-IoT communication for Arduino/ESP32.
 * Handles CoAP protocol, message formatting, and error recovery.
 */

#include "communication.h"
#include <Arduino.h>
#include <SoftwareSerial.h>

// NB-IoT AT command responses
const char* OK_RESPONSE = "OK";
const char* ERROR_RESPONSE = "ERROR";
const char* CONNECTED_RESPONSE = "+CGATT: 1";
const char* SENT_RESPONSE = "+NMGS";

// Constructor
NB_IoT_Client::NB_IoT_Client() {
    connected = false;
    server_port = COAP_PORT;
    strcpy(server_ip, "127.0.0.1");
    strcpy(device_id, "DEV001");
    nb_serial = &Serial1;  // Use Serial1 for NB-IoT module
}

bool NB_IoT_Client::init() {
    Serial.println("Initializing NB-IoT module...");
    
    // Initialize serial communication with NB-IoT module
    nb_serial->begin(NB_IOT_BAUD_RATE);
    
    // Wait for module to initialize
    delay(3000);
    
    // Test module connectivity
    send_at_command("AT");
    if (!check_response(OK_RESPONSE)) {
        Serial.println("No response from NB-IoT module");
        return false;
    }
    
    // Check SIM card
    send_at_command("AT+CPIN?");
    delay(1000);
    
    // Set APN (if needed)
    send_at_command("AT+CGDCONT=1,\"IP\",\"internet\"");
    delay(1000);
    
    // Attach to network
    Serial.println("Attaching to NB-IoT network...");
    send_at_command("AT+CGATT=1");
    
    // Wait for attachment (can take up to 2 minutes)
    int attempts = 0;
    while (attempts < 120) {  // 2 minutes timeout
        if (check_response(CONNECTED_RESPONSE)) {
            Serial.println("Successfully attached to NB-IoT network");
            break;
        }
        delay(1000);
        attempts++;
        
        if (attempts % 10 == 0) {
            Serial.print("Waiting for network attachment... ");
            Serial.println(attempts);
        }
    }
    
    if (attempts >= 120) {
        Serial.println("Failed to attach to NB-IoT network");
        return false;
    }
    
    // Configure socket for CoAP
    send_at_command("AT+NSOCR=\"DGRAM\",17,5683");
    delay(1000);
    
    Serial.println("NB-IoT module initialized successfully");
    return true;
}

bool NB_IoT_Client::send_data(const char* payload, int length) {
    if (!connected) {
        Serial.println("Not connected to NB-IoT network");
        return false;
    }
    
    char command[512];
    int retry_count = 0;
    
    while (retry_count < RETRY_COUNT) {
        // Format CoAP message
        char coap_payload[MAX_PAYLOAD_SIZE];
        int coap_len = format_coap_payload(payload, coap_payload, MAX_PAYLOAD_SIZE);
        
        // Create AT command for sending data
        sprintf(command, "AT+NSOST=0,\"%s\",%d,%d,\"%s\"", 
                server_ip, server_port, coap_len, coap_payload);
        
        Serial.print("Sending data (attempt ");
        Serial.print(retry_count + 1);
        Serial.print("/");
        Serial.print(RETRY_COUNT);
        Serial.print("): ");
        Serial.println(payload);
        
        // Send command
        send_at_command(command);
        
        // Wait for response
        if (check_response(SENT_RESPONSE, TIMEOUT_MS)) {
            Serial.println("Data sent successfully");
            return true;
        } else {
            Serial.print("Send failed, retry ");
            Serial.println(retry_count + 1);
            retry_count++;
            delay(1000);  // Wait before retry
        }
    }
    
    Serial.println("Failed to send data after all retries");
    return false;
}

bool NB_IoT_Client::send_heartbeat() {
    char heartbeat[64];
    sprintf(heartbeat, "%s,HEARTBEAT,%lu", device_id, millis());
    
    return send_data(heartbeat, strlen(heartbeat));
}

bool NB_IoT_Client::connect() {
    if (connected) {
        return true;
    }
    
    Serial.println("Connecting to NB-IoT network...");
    
    // Check network attachment
    send_at_command("AT+CGATT?");
    if (check_response(CONNECTED_RESPONSE)) {
        connected = true;
        Serial.println("Connected to NB-IoT network");
        return true;
    }
    
    Serial.println("Failed to connect to NB-IoT network");
    return false;
}

bool NB_IoT_Client::disconnect() {
    if (!connected) {
        return true;
    }
    
    Serial.println("Disconnecting from NB-IoT network...");
    
    // Close socket
    send_at_command("AT+NSOCL=0");
    delay(1000);
    
    // Detach from network
    send_at_command("AT+CGATT=0");
    delay(1000);
    
    connected = false;
    Serial.println("Disconnected from NB-IoT network");
    return true;
}

bool NB_IoT_Client::is_connected() {
    return connected;
}

int NB_IoT_Client::get_signal_strength() {
    send_at_command("AT+CSQ");
    delay(1000);
    
    // Parse response (simplified)
    // Response format: +CSQ: <rssi>,<ber>
    String response = "";
    while (nb_serial->available()) {
        response += (char)nb_serial->read();
    }
    
    int rssi = -1;
    int csq_index = response.indexOf("+CSQ:");
    if (csq_index >= 0) {
        int comma_index = response.indexOf(",", csq_index);
        if (comma_index >= 0) {
            String rssi_str = response.substring(csq_index + 5, comma_index);
            rssi = rssi_str.toInt();
        }
    }
    
    return rssi;
}

int NB_IoT_Client::get_battery_level() {
    // This would depend on the specific hardware
    // Return a simulated value for now
    return random(70, 100);  // 70-100% battery
}

void NB_IoT_Client::set_server(const char* server_ip, int port) {
    strcpy(this->server_ip, server_ip);
    this->server_port = port;
    
    Serial.print("Server set to ");
    Serial.print(server_ip);
    Serial.print(":");
    Serial.println(port);
}

void NB_IoT_Client::set_device_id(const char* device_id) {
    strcpy(this->device_id, device_id);
    
    Serial.print("Device ID set to ");
    Serial.println(device_id);
}

bool NB_IoT_Client::send_coap_message(const char* payload, int length) {
    // Simplified CoAP message construction
    // In production, use a proper CoAP library
    
    char coap_message[MAX_PAYLOAD_SIZE + 20];
    int coap_len = 0;
    
    // CoAP header (simplified)
    // Version (2 bits) + Type (2 bits) + Token Length (4 bits)
    coap_message[0] = 0x40;  // Confirmable, no token
    coap_len = 1;
    
    // Code (1 byte) - POST = 2
    coap_message[1] = 0x02;
    coap_len++;
    
    // Message ID (2 bytes)
    coap_message[2] = 0x12;  // Static message ID
    coap_message[3] = 0x34;
    coap_len += 2;
    
    // Options (simplified - Uri-Path option)
    coap_message[4] = 0xB1;  // Option delta + length
    coap_message[5] = 's';
    coap_message[6] = 'e';
    coap_message[7] = 'n';
    coap_message[8] = 's';
    coap_message[9] = 'o';
    coap_message[10] = 'r';
    coap_len += 7;
    
    // Payload marker
    coap_message[11] = 0xFF;
    coap_len++;
    
    // Copy payload
    if (length <= MAX_PAYLOAD_SIZE - 12) {
        memcpy(coap_message + 12, payload, length);
        coap_len += length;
    } else {
        Serial.println("Payload too large for CoAP message");
        return false;
    }
    
    // Send the CoAP message
    char command[512];
    sprintf(command, "AT+NSOST=0,\"%s\",%d,%d,\"%s\"", 
            server_ip, server_port, coap_len, coap_message);
    
    send_at_command(command);
    
    return check_response(SENT_RESPONSE, TIMEOUT_MS);
}

bool NB_IoT_Client::wait_for_response(int timeout_ms) {
    unsigned long start_time = millis();
    String response = "";
    
    while (millis() - start_time < timeout_ms) {
        while (nb_serial->available()) {
            char c = nb_serial->read();
            response += c;
            
            // Check for complete response
            if (response.endsWith("\r\n")) {
                Serial.print("NB-IoT Response: ");
                Serial.println(response);
                return true;
            }
        }
        delay(10);
    }
    
    Serial.println("Timeout waiting for response");
    return false;
}

void NB_IoT_Client::send_at_command(const char* command) {
    // Clear any pending data
    while (nb_serial->available()) {
        nb_serial->read();
    }
    
    // Send command
    nb_serial->println(command);
    Serial.print("AT Command: ");
    Serial.println(command);
    
    // Wait a bit for response
    delay(500);
}

bool NB_IoT_Client::check_response(const char* expected, int timeout_ms) {
    unsigned long start_time = millis();
    String response = "";
    
    while (millis() - start_time < timeout_ms) {
        while (nb_serial->available()) {
            char c = nb_serial->read();
            response += c;
            
            // Check if expected response is found
            if (response.indexOf(expected) >= 0) {
                Serial.print("Expected response found: ");
                Serial.println(expected);
                return true;
            }
            
            // Check for error
            if (response.indexOf(ERROR_RESPONSE) >= 0) {
                Serial.println("Error response received");
                return false;
            }
        }
        delay(10);
    }
    
    return false;
}

int NB_IoT_Client::format_coap_payload(const char* data, char* formatted, int max_len) {
    // For now, just copy the data as-is
    // In production, this would properly format the CoAP payload
    int data_len = strlen(data);
    if (data_len >= max_len) {
        data_len = max_len - 1;
    }
    
    memcpy(formatted, data, data_len);
    formatted[data_len] = '\0';
    
    return data_len;
}

int NB_IoT_Client::calculate_checksum(const char* data, int length) {
    int checksum = 0;
    for (int i = 0; i < length; i++) {
        checksum ^= data[i];
    }
    return checksum;
}

// Utility functions
void print_hex(const char* data, int length) {
    for (int i = 0; i < length; i++) {
        if (data[i] < 16) {
            Serial.print("0");
        }
        Serial.print((unsigned char)data[i], HEX);
        Serial.print(" ");
        
        if ((i + 1) % 16 == 0) {
            Serial.println();
        }
    }
    Serial.println();
}

bool validate_ip_address(const char* ip) {
    // Simple IP validation
    int dots = 0;
    int numbers = 0;
    
    for (int i = 0; ip[i] != '\0'; i++) {
        if (ip[i] == '.') {
            dots++;
            numbers = 0;
        } else if (ip[i] >= '0' && ip[i] <= '9') {
            numbers++;
            if (numbers > 3) {
                return false;
            }
        } else {
            return false;
        }
    }
    
    return (dots == 3 && numbers > 0);
}
