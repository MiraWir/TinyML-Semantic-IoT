/*
 * Preprocessor Header for MCU Implementation
 * 
 * Handles data normalization and preprocessing for the encoder.
 * Optimized for microcontroller memory constraints.
 */

#ifndef PREPROCESSOR_H
#define PREPROCESSOR_H

#include <Arduino.h>

class Preprocessor {
public:
    // Constructor
    Preprocessor();
    
    // Initialization
    void init();
    
    // Main preprocessing function
    void normalize(float* input, float* output, int length);
    
    // Parameter management
    void set_parameters(float mean, float std);
    void get_parameters(float& mean, float& std);
    
    // Additional preprocessing functions
    void detrend(float* input, float* output, int length);
    void filter_noise(float* input, float* output, int length);
    
private:
    float mean;      // Mean value for normalization
    float std;       // Standard deviation for normalization
    
    // Internal helper functions
    float calculate_mean(float* data, int length);
    float calculate_std(float* data, int length, float mean);
    void remove_outliers(float* data, int length, float threshold = 2.0);
};

#endif // PREPROCESSOR_H
