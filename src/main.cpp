/*
 * Stage 5b v2 — INMP441 → Edge Impulse classifier
 *
 * Adapted from Edge Impulse's official esp32_microphone.ino example.
 * Key changes: stores audio as int16_t, lets EI handle int16→float
 * conversion internally, uses 16-bit I²S mode, applies 8x software gain.
 *
 * Wiring (INMP441):
 *   VDD -> 3.3V    GND -> GND    L/R -> GND
 *   SD  -> GPIO 7  SCK -> GPIO 8 WS  -> GPIO 9
 */

#include <Arduino.h>
#include <nhanhihi-project-1_inferencing.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2s.h"

// ---- Pin assignments for the INMP441 on YOLO UNO ----
#define I2S_WS    9
#define I2S_SCK   8
#define I2S_SD    7
#define I2S_PORT_NUM  I2S_NUM_0

// ---- Buffers ----
typedef struct {
    int16_t *buffer;
    uint8_t  buf_ready;
    uint32_t buf_count;
    uint32_t n_samples;
} inference_t;

static inference_t inference;
static const uint32_t sample_buffer_size = 2048;
static int16_t sampleBuffer[sample_buffer_size];
static bool record_status = true;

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

    if (!microphone_inference_start(EI_CLASSIFIER_RAW_SAMPLE_COUNT)) {
        Serial.println("ERR: Could not allocate audio buffer");
        return;
    }
    Serial.println("Recording...");
}

void loop() {
    if (!microphone_inference_record()) {
        Serial.println("ERR: Failed to record audio");
        return;
    }

    // Optional: print amplitude of the captured buffer for debugging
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

    signal_t signal;
    signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
    signal.get_data = &microphone_audio_signal_get_data;
    ei_impulse_result_t result = { 0 };

    EI_IMPULSE_ERROR r = run_classifier(&signal, &result, false);
    if (r != EI_IMPULSE_OK) {
        Serial.printf("ERR: classifier failed (%d)\n", r);
        return;
    }

    // Find top prediction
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
    Serial.printf("Top: %s (%.3f)   ",
                  ei_classifier_inferencing_categories[top], top_v);
    for (int i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        Serial.printf("%s=%.2f ",
                      ei_classifier_inferencing_categories[i],
                      result.classification[i].value);
    }
    Serial.println();
    Serial.println();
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

        // Apply 8x software gain (Edge Impulse's example does this)
        for (uint32_t x = 0; x < i2s_bytes_to_read / 2; x++) {
            sampleBuffer[x] = (int16_t)(sampleBuffer[x]) * 8;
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
    // INMP441 outputs 24-bit data in 32-bit frames but I2S driver will
    // truncate appropriately when we use 16-bit mode and the L/R pin
    // tied to GND (left channel).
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