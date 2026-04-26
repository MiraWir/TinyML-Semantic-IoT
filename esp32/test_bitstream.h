// Test bitstream patterns for digital RF transmission
// Various patterns for testing and demonstration

// PATTERN 1: Simple alternating pattern (easy to see in SDR)
const bool bitstream_pattern1[] = {
    1,0,1,0,1,0,1,0,   // preamble: 10101010
    1,1,0,0,1,0,1,0    // data: 11001010
};
const int pattern1_length = 16;

// PATTERN 2: Long preamble for synchronization
const bool bitstream_pattern2[] = {
    1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,  // 32-bit preamble
    1,1,1,1,0,0,0,0,  // sync: 11110000
    1,0,1,1,0,0,1,0,  // data: 10110010
    1,1,0,1,0,0,1,1   // data: 11010011
};
const int pattern2_length = 48;

// PATTERN 3: All ones test (continuous carrier)
const bool bitstream_pattern3[] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};
const int pattern3_length = 32;

// PATTERN 4: All zeros test (no carrier - OOK)
const bool bitstream_pattern4[] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};
const int pattern4_length = 32;

// PATTERN 5: ASCII "HELLO" in binary (8-bit ASCII)
const bool bitstream_pattern5[] = {
    0,1,0,0,1,0,0,0,  // H: 0x48
    0,1,0,0,0,1,0,1,  // E: 0x45
    0,1,0,0,1,1,0,0,  // L: 0x4C
    0,1,0,0,1,1,0,0,  // L: 0x4C
    0,1,0,0,1,1,1,1   // O: 0x4F
};
const int pattern5_length = 40;

// PATTERN 6: Random-like pattern for testing
const bool bitstream_pattern6[] = {
    1,0,0,1,1,0,1,0,0,1,0,1,1,0,0,0,1,1,1,0,1,0,0,1,0,0,1,1,0,1,1,0,0,1
};
const int pattern6_length = 32;

// Pattern selection macros
#define USE_PATTERN 1  // Change this to select different pattern (1-6)

#if USE_PATTERN == 1
    #define bitstream bitstream_pattern1
    #define bitstream_length pattern1_length
    #define PATTERN_NAME "Pattern 1: Simple Alternating"
#elif USE_PATTERN == 2
    #define bitstream bitstream_pattern2
    #define bitstream_length pattern2_length
    #define PATTERN_NAME "Pattern 2: Long Preamble"
#elif USE_PATTERN == 3
    #define bitstream bitstream_pattern3
    #define bitstream_length pattern3_length
    #define PATTERN_NAME "Pattern 3: All Ones (Continuous Carrier)"
#elif USE_PATTERN == 4
    #define bitstream bitstream_pattern4
    #define bitstream_length pattern4_length
    #define PATTERN_NAME "Pattern 4: All Zeros (No Carrier)"
#elif USE_PATTERN == 5
    #define bitstream bitstream_pattern5
    #define bitstream_length pattern5_length
    #define PATTERN_NAME "Pattern 5: ASCII 'HELLO'"
#elif USE_PATTERN == 6
    #define bitstream bitstream_pattern6
    #define bitstream_length pattern6_length
    #define PATTERN_NAME "Pattern 6: Random-like"
#endif
