// ESP32 Digital RF Transmitter - OOK/ASK Implementation
// Converts AM audio transmitter to digital bit transmission

#include <soc/rtc.h>
#include "driver/i2s.h"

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

// Digital bitstream data (replaces audio samples)
const bool bitstream[] = {
    1,0,1,0,1,0,1,0,   // preamble: 10101010
    1,1,0,0,1,0,1,0    // data: 11001010
};
const int bitstream_length = 16;

// Bit timing configuration
const int SAMPLES_PER_BIT = 800;  // 800 I2S samples per bit

// Bit transmission state
int bit_pos = 0;
int sample_counter = 0;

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
  
  Serial.println("Digital RF Transmitter Initialized");
  Serial.print("Bitstream length: ");
  Serial.println(bitstream_length);
  Serial.print("Samples per bit: ");
  Serial.println(SAMPLES_PER_BIT);
  Serial.print("Transmitting pattern: ");
  for(int i = 0; i < bitstream_length; i++) {
    Serial.print(bitstream[i] ? "1" : "0");
  }
  Serial.println();
}

//buffer to store modulated samples, I2S samples of the esp32 are always 16Bit
short buff[1024];
//sine represented in 16 values. at 13MHz sampling rate the resulting carrier is at around 835KHz
int sintab[] = {0, 48, 90, 117, 127, 117, 90, 48, 0, -48, -90, -117, -127, -117, -90, -48};

void loop() 
{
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
        
        // Optional: Print transmission cycle
        static int cycle_count = 0;
        cycle_count++;
        if (cycle_count % 10 == 0) {
          Serial.print("Transmission cycle ");
          Serial.print(cycle_count);
          Serial.println(" completed");
        }
      }
    }
  }
  
  //write the buffer (waits until a buffer is ready to be filled, that's timing for free)
  size_t bytes_written;
  i2s_write(i2s_num, (char*)buff, sizeof(buff), &bytes_written, portMAX_DELAY);
}
