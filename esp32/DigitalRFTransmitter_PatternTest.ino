// ESP32 Digital RF Transmitter - Pattern Testing Version
// Tests different bitstream patterns for digital RF transmission

#include <soc/rtc.h>
#include "driver/i2s.h"
#include "test_bitstream.h"  // Include test patterns

static const i2s_port_t i2s_num = (i2s_port_t)I2S_NUM_0;

// I2S Configuration (unchanged from original)
static const i2s_config_t i2s_config = {
     .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX | I2S_MODE_DAC_BUILT_IN),
     .sample_rate = 1000000,  //not really used
     .bits_per_sample = (i2s_bits_per_sample_t)I2S_BITS_PER_SAMPLE_16BIT, 
     .channel_format = I2S_CHANNEL_FMT_ONLY_RIGHT,
     .communication_format = I2S_COMM_FORMAT_STAND_MSB,
     .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
     .dma_buf_count = 2,
     .dma_buf_len = 1024  //big buffers to avoid noises
};

// Bit timing configuration
const int SAMPLES_PER_BIT = 800;  // 800 I2S samples per bit

// Bit transmission state
int bit_pos = 0;
int sample_counter = 0;

// Pattern cycling for testing
int current_pattern = 1;
const int PATTERNS_TO_TEST = 6;
int pattern_switch_counter = 0;
const int CYCLES_PER_PATTERN = 20;  // Switch pattern every 20 cycles

void setup() 
{
  Serial.begin(115200);
  setCpuFrequencyMhz(240);                              //highest cpu frequency
  i2s_driver_install(i2s_num, &i2s_config, 0, NULL);    //start i2s driver
  i2s_set_pin(i2s_num, NULL);                           //use internal DAC
  i2s_set_sample_rates(i2s_num, 1000000);               //dummy sample rate, since the function fails at high values

  //this is the hack that enables the highest sampling rate possible ~13MHz, have fun
  SET_PERI_REG_BITS(I2S_CLKM_CONF_REG(0), I2S_CLKM_DIV_A_V, 1, I2S_CLKM_DIV_A_S);
  SET_PERI_REG_BITS(I2S_CLKM_CONF_REG(0), I2S_CLKM_DIV_B_V, 1, I2S_CLKM_DIV_B_S);
  SET_PERI_REG_BITS(I2S_CLKM_CONF_REG(0), I2S_CLKM_DIV_NUM_V, 2, I2S_CLKM_DIV_NUM_S); 
  SET_PERI_REG_BITS(I2S_SAMPLE_RATE_CONF_REG(0), I2S_TX_BCK_DIV_NUM_V, 2, I2S_TX_BCK_DIV_NUM_S); 
  
  Serial.println("Digital RF Transmitter - Pattern Testing Version");
  Serial.println("==========================================");
  Serial.print("Current pattern: ");
  Serial.println(PATTERN_NAME);
  Serial.print("Bitstream length: ");
  Serial.println(bitstream_length);
  Serial.print("Samples per bit: ");
  Serial.println(SAMPLES_PER_BIT);
  Serial.print("Transmitting pattern: ");
  for(int i = 0; i < bitstream_length; i++) {
    Serial.print(bitstream[i] ? "1" : "0");
    if ((i + 1) % 8 == 0) Serial.print(" ");  // Add space every 8 bits
  }
  Serial.println();
  Serial.print("Data rate: ");
  Serial.print(13000000 / SAMPLES_PER_BIT / 16);  // Approximate data rate
  Serial.println(" bps");
  Serial.println();
  Serial.println("Patterns will cycle automatically every 20 transmission cycles");
  Serial.println("Send 'p' via serial to manually switch patterns");
  Serial.println("Send 's' to show current status");
  Serial.println("Send '1'-'6' to select specific pattern");
  Serial.println("==========================================");
}

//buffer to store modulated samples, I2S samples of the esp32 are always 16Bit
short buff[1024];
//sine represented in 16 values. at 13MHz sampling rate the resulting carrier is at around 835KHz
int sintab[] = {0, 48, 90, 117, 127, 117, 90, 48, 0, -48, -90, -117, -127, -117, -90, -48};

void switch_pattern(int new_pattern) {
  current_pattern = new_pattern;
  bit_pos = 0;
  sample_counter = 0;
  pattern_switch_counter = 0;
  
  Serial.print("Switched to Pattern ");
  Serial.print(current_pattern);
  Serial.print(": ");
  
  // Update the pattern macros by redefining them
  #undef bitstream
  #undef bitstream_length
  #undef PATTERN_NAME
  
  switch(current_pattern) {
    case 1:
      #define bitstream bitstream_pattern1
      #define bitstream_length pattern1_length
      #define PATTERN_NAME "Pattern 1: Simple Alternating"
      break;
    case 2:
      #define bitstream bitstream_pattern2
      #define bitstream_length pattern2_length
      #define PATTERN_NAME "Pattern 2: Long Preamble"
      break;
    case 3:
      #define bitstream bitstream_pattern3
      #define bitstream_length pattern3_length
      #define PATTERN_NAME "Pattern 3: All Ones (Continuous Carrier)"
      break;
    case 4:
      #define bitstream bitstream_pattern4
      #define bitstream_length pattern4_length
      #define PATTERN_NAME "Pattern 4: All Zeros (No Carrier)"
      break;
    case 5:
      #define bitstream bitstream_pattern5
      #define bitstream_length pattern5_length
      #define PATTERN_NAME "Pattern 5: ASCII 'HELLO'"
      break;
    case 6:
      #define bitstream bitstream_pattern6
      #define bitstream_length pattern6_length
      #define PATTERN_NAME "Pattern 6: Random-like"
      break;
  }
  
  Serial.println(PATTERN_NAME);
  Serial.print("Bitstream: ");
  for(int i = 0; i < bitstream_length; i++) {
    Serial.print(bitstream[i] ? "1" : "0");
    if ((i + 1) % 8 == 0) Serial.print(" ");
  }
  Serial.println();
}

void show_status() {
  Serial.println("=== Current Status ===");
  Serial.print("Pattern: ");
  Serial.println(PATTERN_NAME);
  Serial.print("Bit position: ");
  Serial.print(bit_pos);
  Serial.print("/");
  Serial.println(bitstream_length);
  Serial.print("Sample counter: ");
  Serial.print(sample_counter);
  Serial.print("/");
  Serial.println(SAMPLES_PER_BIT);
  Serial.print("Transmission cycles: ");
  Serial.println(pattern_switch_counter);
  Serial.print("Current bit: ");
  Serial.println(bitstream[bit_pos] ? "1" : "0");
  Serial.println("====================");
}

void check_serial_commands() {
  if (Serial.available()) {
    char command = Serial.read();
    
    switch(command) {
      case 'p':
        current_pattern = (current_pattern % PATTERNS_TO_TEST) + 1;
        switch_pattern(current_pattern);
        break;
        
      case 's':
        show_status();
        break;
        
      case '1':
      case '2':
      case '3':
      case '4':
      case '5':
      case '6':
        switch_pattern(command - '0');
        break;
        
      default:
        Serial.println("Commands:");
        Serial.println("  p - Next pattern");
        Serial.println("  s - Show status");
        Serial.println("  1-6 - Select pattern");
        break;
    }
  }
}

void loop() 
{
  // Check for serial commands
  check_serial_commands();
  
  //fill the sound buffer with digital modulation
  for(int i = 0; i < 1024; i+=16)
  {
    // Get current bit for this portion of the buffer
    bool current_bit = bitstream[bit_pos];
    
    // Determine amplitude based on modulation scheme
    // OOK: 255 for bit=1, 0 for bit=0
    // ASK: 255 for bit=1, 30 for bit=0 (uncomment to use ASK)
    int amplitude;
    if (current_bit) {
      amplitude = 255;   // carrier ON for bit 1
    } else {
      amplitude = 0;     // carrier OFF for bit 0 (OOK)
      // amplitude = 30;  // low amplitude for bit 0 (ASK)
    }
    
    // Generate modulated carrier for this bit
    //modulating that bit on the 16 values of the carrier wave (respect to I2S byte order, 16Bit/Sample)
    for(int j = 0; j < 16; j += 4)
    {          
      buff[i + j + 1] = (sintab[j + 0] * amplitude + 0x8000);
      buff[i + j + 0] = (sintab[j + 1] * amplitude + 0x8000);
      buff[i + j + 3] = (sintab[j + 2] * amplitude + 0x8000);
      buff[i + j + 2] = (sintab[j + 3] * amplitude + 0x8000);
    }
    
    // Update timing counters
    sample_counter++;
    
    // Check if we've transmitted enough samples for current bit
    if (sample_counter >= SAMPLES_PER_BIT) {
      sample_counter = 0;
      bit_pos++;
      
      // Loop back to beginning of bitstream
      if (bit_pos >= bitstream_length) {
        bit_pos = 0;
        pattern_switch_counter++;
        
        // Switch patterns automatically after certain cycles
        if (pattern_switch_counter >= CYCLES_PER_PATTERN) {
          current_pattern = (current_pattern % PATTERNS_TO_TEST) + 1;
          switch_pattern(current_pattern);
        }
        
        // Report transmission cycle
        Serial.print("Pattern ");
        Serial.print(current_pattern);
        Serial.print(" cycle ");
        Serial.print(pattern_switch_counter);
        Serial.println(" completed");
      }
    }
  }
  
  //write the buffer (waits until a buffer is ready to be filled, that's timing for free)
  size_t bytes_written;
  i2s_write(i2s_num, (char*)buff, sizeof(buff), &bytes_written, portMAX_DELAY);
}
