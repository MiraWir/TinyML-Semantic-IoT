// ESP32 Digital RF Transmitter - First Packet Structure
// Implements simple packet: [preamble][sync][data]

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

// First packet structure
const bool packet_preamble[] = {1,0,1,0,1,0,1,0};  // 10101010
const bool packet_sync[] = {1,1,1,1,0,0,0,0};  // 11110000
const bool packet_data[] = {1,0,1,1,0,0,1,0};    // 10110010

const int PREAMBLE_LENGTH = 8;
const int SYNC_LENGTH = 8;
const int DATA_LENGTH = 8;
const int PACKET_LENGTH = PREAMBLE_LENGTH + SYNC_LENGTH + DATA_LENGTH;  // 24 bits

// Bit timing configuration
const int SAMPLES_PER_BIT = 800;  // 800 I2S samples per bit

// Packet transmission state
int bit_pos = 0;
int sample_counter = 0;
bool packet_buffer[PACKET_LENGTH];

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
  
  Serial.println("ESP32 Digital RF Transmitter - Packet Structure Test");
  Serial.println("=============================================");
  Serial.print("Preamble: ");
  for(int i = 0; i < PREAMBLE_LENGTH; i++) {
    Serial.print(packet_preamble[i] ? "1" : "0");
  }
  Serial.println();
  Serial.print("Sync: ");
  for(int i = 0; i < SYNC_LENGTH; i++) {
    Serial.print(packet_sync[i] ? "1" : "0");
  }
  Serial.println();
  Serial.print("Data: ");
  for(int i = 0; i < DATA_LENGTH; i++) {
    Serial.print(packet_data[i] ? "1" : "0");
  }
  Serial.println();
  Serial.print("Total packet length: ");
  Serial.println(PACKET_LENGTH);
  Serial.print("Samples per bit: ");
  Serial.println(SAMPLES_PER_BIT);
  Serial.print("Expected data rate: ");
  Serial.print(13000000 / SAMPLES_PER_BIT / 16);
  Serial.println(" bps");
  Serial.println();
  Serial.println("Packet structure: [10101010][11110000][10110010]");
  Serial.println("Ready for RTL-SDR validation");
  Serial.println("=============================================");
  
  // Assemble first packet
  assemble_packet();
}

//buffer to store modulated samples, I2S samples of the esp32 are always 16Bit
short buff[1024];
//sine represented in 16 values. at 13MHz sampling rate the resulting carrier is at around 835KHz
int sintab[] = {0, 48, 90, 117, 127, 117, 90, 48, 0, -48, -90, -117, -127, -117, -90, -48};

void assemble_packet() {
  // Copy preamble
  memcpy(packet_buffer, packet_preamble, PREAMBLE_LENGTH);
  // Copy sync
  memcpy(packet_buffer + PREAMBLE_LENGTH, packet_sync, SYNC_LENGTH);
  // Copy data
  memcpy(packet_buffer + PREAMBLE_LENGTH + SYNC_LENGTH, packet_data, DATA_LENGTH);
  
  Serial.println("Packet assembled:");
  Serial.print("Bits: ");
  for(int i = 0; i < PACKET_LENGTH; i++) {
    Serial.print(packet_buffer[i] ? "1" : "0");
    if ((i + 1) % 8 == 0) Serial.print(" ");
  }
  Serial.println();
}

void loop() 
{
  //fill the sound buffer with digital modulation
  for(int i = 0; i < 1024; i+=16)
  {
    // Get current bit from packet
    bool current_bit = packet_buffer[bit_pos];
    
    // Determine amplitude based on modulation scheme
    // OOK: 255 for bit=1, 0 for bit=0
    int amplitude;
    if (current_bit) {
      amplitude = 255;   // carrier ON for bit 1
    } else {
      amplitude = 0;     // carrier OFF for bit 0 (OOK)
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
      
      // Loop back to beginning of packet
      if (bit_pos >= PACKET_LENGTH) {
        bit_pos = 0;
        
        // Optional: Print packet completion
        static int packet_count = 0;
        packet_count++;
        if (packet_count % 10 == 0) {
          Serial.print("Packet ");
          Serial.print(packet_count);
          Serial.println(" transmitted");
        }
      }
    }
  }
  
  //write the buffer (waits until a buffer is ready to be filled, that's timing for free)
  size_t bytes_written;
  i2s_write(i2s_num, (char*)buff, sizeof(buff), &bytes_written, portMAX_DELAY);
}
