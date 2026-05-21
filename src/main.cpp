/*
 * Stage 5b v2 — INMP441 → Edge Impulse classifier + OLED Display
 * With Median Filter (Moving Window) for prediction smoothing.
 *
 * Adapted from Edge Impulse's official esp32_microphone.ino example.
 * Key changes: stores audio as int16_t, lets EI handle int16→float
 * conversion internally, uses 16-bit I²S mode, applies 8x software gain.
 *
 * Wiring (INMP441):
 * VDD -> 3.3V    GND -> GND    L/R -> GND
 * SD  -> GPIO 7  SCK -> GPIO 8 WS  -> GPIO 9
 * * Wiring (OLED 0.96"):
 * Cắm dây Grove vào bất kỳ cổng I2C nào trên YOLO UNO (I2C1 - I2C4)
 */

#include <Arduino.h>
#include <nhanhihi-project-1-cloned_inferencing.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2s.h"

// ---- THÊM THƯ VIỆN ĐIỀU KHIỂN MÀN HÌNH OLED ----
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128 // Chiều rộng màn hình OLED (pixels)
#define SCREEN_HEIGHT 64 // Chiều cao màn hình OLED (pixels)

// Khởi tạo đối tượng màn hình OLED với địa chỉ I2C mặc định là 0x3C
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

// ---- THÊM CẤU HÌNH BỘ LỌC LÀM MƯỢT NHÃN (YOUR CONTRIBUTION) ----
#define FILTER_SIZE 5 // Kích thước cửa sổ lọc (lưu 5 lần dự đoán gần nhất)
int prediction_history[FILTER_SIZE] = {-1, -1, -1, -1, -1};
float confidence_history[FILTER_SIZE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
int history_index = 0;

// Set to 1 to enable peak/mean debug prints over Serial
#define DEBUG 0

// Guard flag: set true only after all hardware init succeeds
static bool system_ready = false;

// ---- DC OFFSET FILTER VARIABLES ----
// The running average of the DC offset
static float dc_offset = 0.0f; 

// The 'leak' factor. 
// 0.995 is standard for audio. Closer to 1.0 = slower adjustment, more stable.
// Closer to 0.0 = fast adjustment, but might kill low bass frequencies.
static const float DC_ALPHA = 0.995f; 
// ------------------------------------
// -----------------------------------------------------------------

// ---- Pin assignments for the INMP441 on YOLO UNO ----
#define I2S_WS    9
#define I2S_SCK   8
#define I2S_SD    7
#define I2S_PORT_NUM  I2S_NUM_0

// ---- Buffers ----
typedef struct {
    int16_t *buffer;
    volatile uint8_t buf_ready;  // volatile: written by task, read by loop()
    uint32_t buf_count;
    uint32_t n_samples;
} inference_t;

static inference_t inference;
static const uint32_t sample_buffer_size = 2048;
static int16_t sampleBuffer[sample_buffer_size];
static bool record_status = true;

// One-pole high-pass filter to remove DC offset before inference.
static float hp_prev_input = 0.0f;
static float hp_prev_output = 0.0f;
static constexpr float HP_ALPHA = 0.9921768f; // ~20 Hz cutoff at 16 kHz sample rate

static inline int16_t high_pass_dc_block(int16_t input) {
    float x = (float)input;
    float y = HP_ALPHA * (hp_prev_output + x - hp_prev_input);

    hp_prev_input = x;
    hp_prev_output = y;

    if (y > 32767.0f) y = 32767.0f;
    if (y < -32768.0f) y = -32768.0f;

    return (int16_t)y;
}

// ---- Forward declarations ----
static bool microphone_inference_start(uint32_t n_samples);
static bool microphone_inference_record(void);
static int  microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr);
static int  i2s_init(uint32_t sampling_rate);
static void capture_samples(void* arg);
static void audio_inference_callback(uint32_t n_bytes);

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("\nStage 5b v2 — mic + Edge Impulse (proper pattern)");
    Serial.printf("Classes: ");
    for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.print(ei_classifier_inferencing_categories[i]);
        Serial.print(i == EI_CLASSIFIER_LABEL_COUNT - 1 ? "\n" : ", ");
    }
    Serial.printf("Sample length: %d ms\n", EI_CLASSIFIER_RAW_SAMPLE_COUNT / 16);
    Serial.println("Starting inference in 2 seconds...");
    delay(2000);

    // ---- KHỞI ĐỘNG MÀN HÌNH OLED TRƯỚC (init hardware before starting background tasks) ----
    if(!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
        Serial.println("ERR: OLED allocated failed!");
    } else {
        display.clearDisplay();
        display.setTextSize(1);
        display.setTextColor(WHITE);
        display.setCursor(10, 15);
        display.println("Infant Cry Monitor");
        display.setCursor(10, 35);
        display.println("System Ready...");
        display.display();
        delay(1500);
    }
    // ----------------------------------------

    if (!microphone_inference_start(EI_CLASSIFIER_RAW_SAMPLE_COUNT)) {
        Serial.println("ERR: Could not allocate audio buffer");
        return;
    }

    system_ready = true;
    Serial.println("Recording...");
}

void loop() {
    // Guard: do nothing until all hardware is confirmed ready
    if (!system_ready) { delay(10); return; }

    if (!microphone_inference_record()) {
        Serial.println("ERR: Failed to record audio");
        return;
    }

#if DEBUG
    // Print amplitude of the captured buffer for debugging
    int16_t peak = 0;
    int32_t sum_abs = 0;
    for (uint32_t i = 0; i < inference.n_samples; i++) {
        int16_t v = inference.buffer[i];
        int16_t av = v < 0 ? -v : v;
        if (av > peak) peak = av;
        sum_abs += av;
    }
    Serial.printf("  buf peak=%d  mean=%ld\n",
                  (int)peak, (long)(sum_abs / inference.n_samples));
#endif

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
    signal.get_data = &microphone_audio_signal_get_data;
    ei_impulse_result_t result = { 0 };

    EI_IMPULSE_ERROR r = run_classifier(&signal, &result, false);
    if (r != EI_IMPULSE_OK) {
        Serial.printf("ERR: classifier failed (%d)\n", r);
        return;
    }

    // 1. Tìm phân loại cao nhất từ mô hình AI (Raw Top Prediction)
    int top = 0;
    float top_v = result.classification[0].value;
    for (int i = 1; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > top_v) {
            top_v = result.classification[i].value;
            top = i;
        }
    }

    Serial.printf("  DSP %d ms / NN %d ms   ->   ",
                  result.timing.dsp, result.timing.classification);
    Serial.printf("Raw Top: %s (%.3f)\n",
                  ei_classifier_inferencing_categories[top], top_v);

    // ---- 2. THUẬT TOÁN BỘ LỌC LÀM MƯỢT TRUNG VỊ (YOUR CONTRIBUTION) ----
    // Only store in history if confidence meets threshold; otherwise mark slot uncertain
    if (top_v >= EI_CLASSIFIER_THRESHOLD) {
        prediction_history[history_index] = top;
        confidence_history[history_index] = top_v;
    } else {
        prediction_history[history_index] = -1;
        confidence_history[history_index] = 0.0f;
    }
    history_index = (history_index + 1) % FILTER_SIZE;

    // Đếm tần suất xuất hiện của các nhãn trong bộ đệm
    int counts[EI_CLASSIFIER_LABEL_COUNT] = {0};
    for (int i = 0; i < FILTER_SIZE; i++) {
        if (prediction_history[i] != -1) {
            counts[prediction_history[i]]++;
        }
    }

    // Tìm nhãn xuất hiện nhiều nhất (Bầu chọn số đông)
    int filtered_top = top;
    int max_count = 0;
    for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (counts[i] > max_count) {
            max_count = counts[i];
            filtered_top = i;
        }
    }
    // --------------------------------------------------------------------

    // ---- 3. CẬP NHẬT KẾT QUẢ ĐÃ LỌC LÊN MÀN HÌNH OLED ----
    const char* filtered_label = ei_classifier_inferencing_categories[filtered_top];

    // Average the stored confidences for the winning label across the history window
    // (avoids showing current-frame confidence for a label chosen by past votes)
    float confidence = 0.0f;
    int conf_count = 0;
    for (int i = 0; i < FILTER_SIZE; i++) {
        if (prediction_history[i] == filtered_top) {
            confidence += confidence_history[i];
            conf_count++;
        }
    }
    if (conf_count > 0) confidence /= conf_count;

    display.clearDisplay();

    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(0, 0);
    display.println("--- DETECTED STATE ---");

    // Use size 1 for labels longer than 8 chars to prevent horizontal overflow at size 2
    display.setTextSize(strlen(filtered_label) > 8 ? 1 : 2);
    display.setCursor(0, 22);
    display.println(filtered_label);

    display.setTextSize(1);
    display.setCursor(0, 54);
    display.print("Confidence: ");
    display.print(confidence * 100, 0);
    display.println("%");

    display.display();
    // -----------------------------------------------------
}

// ---- Edge Impulse integration helpers (adapted from official example) ----

static void audio_inference_callback(uint32_t n_bytes) {
    for (uint32_t i = 0; i < n_bytes >> 1; i++) {
        inference.buffer[inference.buf_count++] = sampleBuffer[i];
        if (inference.buf_count >= inference.n_samples) {
            inference.buf_count = 0;
            inference.buf_ready = 1;
        }
    }
}

static void capture_samples(void* arg) {
    const int32_t i2s_bytes_to_read = (uint32_t)arg;
    size_t bytes_read = i2s_bytes_to_read;

    while (record_status) {
        i2s_read(I2S_PORT_NUM, (void*)sampleBuffer, i2s_bytes_to_read, &bytes_read, 100);

        if ((int)bytes_read <= 0) continue;

        // Process each 16-bit audio sample
        for (uint32_t x = 0; x < i2s_bytes_to_read / 2; x++) {
            
            // 1. Read the raw sample from the mic
            int16_t raw_sample = sampleBuffer[x];

            // 2. Update the running average (the DC offset)
            // This is the core of the Leaky Integrator IIR filter
            dc_offset = (DC_ALPHA * dc_offset) + ((1.0f - DC_ALPHA) * (float)raw_sample);

            // 3. Subtract the offset to center the wave at exactly 0
            float centered_sample = (float)raw_sample - dc_offset;

            // 4. Apply your software gain to the cleanly centered signal
            int32_t amplified_sample = (int32_t)(centered_sample * 8.0f);

            // 5. Hard clip the signal to prevent integer overflow/distortion 
            // before casting back to 16-bit
            if (amplified_sample > 32767) amplified_sample = 32767;
            if (amplified_sample < -32768) amplified_sample = -32768;

            // 6. Save it back to the buffer for Edge Impulse
            sampleBuffer[x] = (int16_t)amplified_sample;
        }

        if (record_status) {
            audio_inference_callback(i2s_bytes_to_read);
        }
    }
    vTaskDelete(NULL);
}

static bool microphone_inference_start(uint32_t n_samples) {
    inference.buffer = (int16_t*)malloc(n_samples * sizeof(int16_t));
    if (inference.buffer == NULL) return false;

    inference.buf_count = 0;
    inference.n_samples = n_samples;
    inference.buf_ready = 0;
    hp_prev_input = 0.0f;
    hp_prev_output = 0.0f;

    if (i2s_init(EI_CLASSIFIER_FREQUENCY) != 0) {
        Serial.println("Failed to start I2S");
        return false;
    }
    delay(100);
    record_status = true;

    xTaskCreate(capture_samples, "CaptureSamples", 1024 * 32,
                (void*)sample_buffer_size, 10, NULL);
    return true;
}

static bool microphone_inference_record(void) {
    while (inference.buf_ready == 0) {
        delay(10);
    }
    inference.buf_ready = 0;
    return true;
}

static int microphone_audio_signal_get_data(size_t offset, size_t length, float *out_ptr) {
    numpy::int16_to_float(&inference.buffer[offset], out_ptr, length);
    return 0;
}

static int i2s_init(uint32_t sampling_rate) {
    i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = sampling_rate,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = 0,
        .dma_buf_count = 8,
        .dma_buf_len = 512,
        .use_apll = false,
        .tx_desc_auto_clear = false,
        .fixed_mclk = -1,
    };

    i2s_pin_config_t pin_config = {
        .bck_io_num   = I2S_SCK,
        .ws_io_num    = I2S_WS,
        .data_out_num = -1,
        .data_in_num  = I2S_SD,
    };

    if (i2s_driver_install(I2S_PORT_NUM, &i2s_config, 0, NULL) != ESP_OK) {
        Serial.println("i2s_driver_install failed");
        return -1;
    }
    if (i2s_set_pin(I2S_PORT_NUM, &pin_config) != ESP_OK) {
        Serial.println("i2s_set_pin failed");
        return -1;
    }
    i2s_zero_dma_buffer(I2S_PORT_NUM);
    return 0;
}