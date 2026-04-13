/*
 * GPU Accelerated Image Processing using CUDA
 * =============================================
 * Operations: Gaussian Filtering, Sobel Edge Detection, Dilation & Erosion
 * Compares CPU vs GPU performance for each operation.
 *
 * Supports: JPEG, PNG, BMP, TGA input (via stb_image)
 * Output:   PNG files (via stb_image_write)
 *
 * Setup    : wget https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
 *            wget https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
 * Compile  : nvcc -o image_processing image_processing.cu -lm
 * Run      : ./image_processing input.jpg
 */

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

// ─── Error-checking macro ───────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// ─── Block dimensions ───────────────────────────────────────────────────────
#define BLOCK_SIZE 16

// ─── Timer helper ───────────────────────────────────────────────────────────
double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Convert RGB to Grayscale (on host)
// ═══════════════════════════════════════════════════════════════════════════

unsigned char* rgb_to_gray(const unsigned char* rgb, int w, int h, int channels) {
    unsigned char* gray = (unsigned char*)malloc(w * h);
    for (int i = 0; i < w * h; i++) {
        if (channels >= 3) {
            // Standard luminance formula
            float r = rgb[i * channels + 0];
            float g = rgb[i * channels + 1];
            float b = rgb[i * channels + 2];
            gray[i] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
        } else {
            gray[i] = rgb[i * channels];
        }
    }
    return gray;
}

// ═══════════════════════════════════════════════════════════════════════════
//  1.  GAUSSIAN FILTER  (5×5 kernel, σ ≈ 1.0)
// ═══════════════════════════════════════════════════════════════════════════

__constant__ float d_gauss[25];

static const float h_gauss[25] = {
    1,  4,  7,  4, 1,
    4, 16, 26, 16, 4,
    7, 26, 41, 26, 7,
    4, 16, 26, 16, 4,
    1,  4,  7,  4, 1
};
static const float GAUSS_SUM = 273.0f;

// ── CPU version ──────────────────────────────────────────────────────────
void gaussian_filter_cpu(const unsigned char* in, unsigned char* out,
                         int w, int h) {
    int half = 2;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float sum = 0.0f;
            for (int ky = -half; ky <= half; ky++) {
                for (int kx = -half; kx <= half; kx++) {
                    int nx = min(max(x + kx, 0), w - 1);
                    int ny = min(max(y + ky, 0), h - 1);
                    sum += in[ny * w + nx] *
                           h_gauss[(ky + half) * 5 + (kx + half)];
                }
            }
            out[y * w + x] = (unsigned char)(sum / GAUSS_SUM);
        }
    }
}

// ── GPU kernel ───────────────────────────────────────────────────────────
__global__ void gaussian_filter_gpu(const unsigned char* in,
                                    unsigned char* out,
                                    int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int half = 2;
    float sum = 0.0f;
    for (int ky = -half; ky <= half; ky++) {
        for (int kx = -half; kx <= half; kx++) {
            int nx = min(max(x + kx, 0), w - 1);
            int ny = min(max(y + ky, 0), h - 1);
            sum += in[ny * w + nx] *
                   d_gauss[(ky + half) * 5 + (kx + half)];
        }
    }
    out[y * w + x] = (unsigned char)(sum / 273.0f);
}

// ═══════════════════════════════════════════════════════════════════════════
//  2.  SOBEL EDGE DETECTION
// ═══════════════════════════════════════════════════════════════════════════

// ── CPU version ──────────────────────────────────────────────────────────
void sobel_cpu(const unsigned char* in, unsigned char* out, int w, int h) {
    const int Gx[3][3] = {{ -1, 0, 1 }, { -2, 0, 2 }, { -1, 0, 1 }};
    const int Gy[3][3] = {{ -1,-2,-1 }, {  0, 0, 0 }, {  1, 2, 1 }};

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float sx = 0, sy = 0;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int nx = min(max(x + kx, 0), w - 1);
                    int ny = min(max(y + ky, 0), h - 1);
                    float val = in[ny * w + nx];
                    sx += val * Gx[ky + 1][kx + 1];
                    sy += val * Gy[ky + 1][kx + 1];
                }
            }
            float mag = sqrtf(sx * sx + sy * sy);
            out[y * w + x] = (unsigned char)(mag > 255.0f ? 255 : mag);
        }
    }
}

// ── GPU kernel ───────────────────────────────────────────────────────────
__global__ void sobel_gpu(const unsigned char* in, unsigned char* out,
                          int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int Gx[3][3] = {{ -1, 0, 1 }, { -2, 0, 2 }, { -1, 0, 1 }};
    const int Gy[3][3] = {{ -1,-2,-1 }, {  0, 0, 0 }, {  1, 2, 1 }};

    float sx = 0, sy = 0;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), w - 1);
            int ny = min(max(y + ky, 0), h - 1);
            float val = in[ny * w + nx];
            sx += val * Gx[ky + 1][kx + 1];
            sy += val * Gy[ky + 1][kx + 1];
        }
    }
    float mag = sqrtf(sx * sx + sy * sy);
    out[y * w + x] = (unsigned char)(mag > 255.0f ? 255 : mag);
}

// ═══════════════════════════════════════════════════════════════════════════
//  3.  MORPHOLOGICAL OPERATIONS  (3×3 square structuring element)
// ═══════════════════════════════════════════════════════════════════════════

void dilate_cpu(const unsigned char* in, unsigned char* out, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            unsigned char maxVal = 0;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int nx = min(max(x + kx, 0), w - 1);
                    int ny = min(max(y + ky, 0), h - 1);
                    unsigned char val = in[ny * w + nx];
                    if (val > maxVal) maxVal = val;
                }
            }
            out[y * w + x] = maxVal;
        }
    }
}

void erode_cpu(const unsigned char* in, unsigned char* out, int w, int h) {
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            unsigned char minVal = 255;
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int nx = min(max(x + kx, 0), w - 1);
                    int ny = min(max(y + ky, 0), h - 1);
                    unsigned char val = in[ny * w + nx];
                    if (val < minVal) minVal = val;
                }
            }
            out[y * w + x] = minVal;
        }
    }
}

__global__ void dilate_gpu(const unsigned char* in, unsigned char* out,
                           int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    unsigned char maxVal = 0;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), w - 1);
            int ny = min(max(y + ky, 0), h - 1);
            unsigned char val = in[ny * w + nx];
            if (val > maxVal) maxVal = val;
        }
    }
    out[y * w + x] = maxVal;
}

__global__ void erode_gpu(const unsigned char* in, unsigned char* out,
                          int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    unsigned char minVal = 255;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            int nx = min(max(x + kx, 0), w - 1);
            int ny = min(max(y + ky, 0), h - 1);
            unsigned char val = in[ny * w + nx];
            if (val < minVal) minVal = val;
        }
    }
    out[y * w + x] = minVal;
}

// ═══════════════════════════════════════════════════════════════════════════
//  Generate test image if no file supplied
// ═══════════════════════════════════════════════════════════════════════════

unsigned char* generate_test_image(int w, int h) {
    unsigned char* img = (unsigned char*)malloc(w * h);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int cx = w / 2, cy = h / 2, r = w / 4;
            int dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy < r * r)
                img[y * w + x] = 200;
            else
                img[y * w + x] = (unsigned char)((x + y) % 256);
        }
    }
    return img;
}

// ═══════════════════════════════════════════════════════════════════════════
//  MAIN
// ═══════════════════════════════════════════════════════════════════════════

int main(int argc, char** argv) {
    int width, height;
    unsigned char* h_input;

    // ── Load or generate image ───────────────────────────────────────────
    if (argc >= 2) {
        int channels;
        unsigned char* rgb_data = stbi_load(argv[1], &width, &height,
                                            &channels, 0);
        if (!rgb_data) {
            fprintf(stderr, "Error: Cannot load '%s'\n", argv[1]);
            fprintf(stderr, "Supported formats: JPEG, PNG, BMP, TGA\n");
            exit(1);
        }
        printf("Loaded image: %s  (%d x %d, %d channels)\n",
               argv[1], width, height, channels);

        // Convert to grayscale
        h_input = rgb_to_gray(rgb_data, width, height, channels);
        stbi_image_free(rgb_data);

        // Save the grayscale input so you can verify it
        stbi_write_png("input_grayscale.png", width, height, 1, h_input,
                       width);
        printf("  -> Saved grayscale input: input_grayscale.png\n");
    } else {
        width = 2048; height = 2048;
        h_input = generate_test_image(width, height);
        stbi_write_png("test_input.png", width, height, 1, h_input, width);
        printf("No input file given – generated test image (2048x2048)\n");
    }

    int img_size = width * height * sizeof(unsigned char);

    // ── Allocate host output buffers ─────────────────────────────────────
    unsigned char* h_out_cpu = (unsigned char*)malloc(img_size);
    unsigned char* h_out_gpu = (unsigned char*)malloc(img_size);

    // ── Allocate device memory ───────────────────────────────────────────
    unsigned char *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input,  img_size));
    CUDA_CHECK(cudaMalloc(&d_output, img_size));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, img_size, cudaMemcpyHostToDevice));

    // Copy Gaussian kernel to constant memory
    CUDA_CHECK(cudaMemcpyToSymbol(d_gauss, h_gauss, 25 * sizeof(float)));

    // ── Grid / block configuration ───────────────────────────────────────
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((width + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (height + BLOCK_SIZE - 1) / BLOCK_SIZE);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("\n");
    printf("=================================================================\n");
    printf("  Operation            CPU (ms)    GPU (ms)    Speedup\n");
    printf("=================================================================\n");

    // ── 1. Gaussian Filter ───────────────────────────────────────────────
    {
        double t0 = get_time_ms();
        gaussian_filter_cpu(h_input, h_out_cpu, width, height);
        double cpu_ms = get_time_ms() - t0;

        CUDA_CHECK(cudaEventRecord(start));
        gaussian_filter_gpu<<<grid, block>>>(d_input, d_output, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float gpu_ms; cudaEventElapsedTime(&gpu_ms, start, stop);

        CUDA_CHECK(cudaMemcpy(h_out_gpu, d_output, img_size,
                              cudaMemcpyDeviceToHost));

        stbi_write_png("out_gaussian_cpu.png", width, height, 1,
                       h_out_cpu, width);
        stbi_write_png("out_gaussian_gpu.png", width, height, 1,
                       h_out_gpu, width);

        printf("  Gaussian Filter    %10.2f  %10.2f    %.2fx\n",
               cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }

    // ── 2. Sobel Edge Detection ──────────────────────────────────────────
    {
        double t0 = get_time_ms();
        sobel_cpu(h_input, h_out_cpu, width, height);
        double cpu_ms = get_time_ms() - t0;

        CUDA_CHECK(cudaEventRecord(start));
        sobel_gpu<<<grid, block>>>(d_input, d_output, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float gpu_ms; cudaEventElapsedTime(&gpu_ms, start, stop);

        CUDA_CHECK(cudaMemcpy(h_out_gpu, d_output, img_size,
                              cudaMemcpyDeviceToHost));

        stbi_write_png("out_sobel_cpu.png", width, height, 1,
                       h_out_cpu, width);
        stbi_write_png("out_sobel_gpu.png", width, height, 1,
                       h_out_gpu, width);

        printf("  Sobel Edge Det.    %10.2f  %10.2f    %.2fx\n",
               cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }

    // ── 3. Dilation ──────────────────────────────────────────────────────
    {
        double t0 = get_time_ms();
        dilate_cpu(h_input, h_out_cpu, width, height);
        double cpu_ms = get_time_ms() - t0;

        CUDA_CHECK(cudaEventRecord(start));
        dilate_gpu<<<grid, block>>>(d_input, d_output, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float gpu_ms; cudaEventElapsedTime(&gpu_ms, start, stop);

        CUDA_CHECK(cudaMemcpy(h_out_gpu, d_output, img_size,
                              cudaMemcpyDeviceToHost));

        stbi_write_png("out_dilate_cpu.png", width, height, 1,
                       h_out_cpu, width);
        stbi_write_png("out_dilate_gpu.png", width, height, 1,
                       h_out_gpu, width);

        printf("  Dilation           %10.2f  %10.2f    %.2fx\n",
               cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }

    // ── 4. Erosion ───────────────────────────────────────────────────────
    {
        double t0 = get_time_ms();
        erode_cpu(h_input, h_out_cpu, width, height);
        double cpu_ms = get_time_ms() - t0;

        CUDA_CHECK(cudaEventRecord(start));
        erode_gpu<<<grid, block>>>(d_input, d_output, width, height);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float gpu_ms; cudaEventElapsedTime(&gpu_ms, start, stop);

        CUDA_CHECK(cudaMemcpy(h_out_gpu, d_output, img_size,
                              cudaMemcpyDeviceToHost));

        stbi_write_png("out_erode_cpu.png", width, height, 1,
                       h_out_cpu, width);
        stbi_write_png("out_erode_gpu.png", width, height, 1,
                       h_out_gpu, width);

        printf("  Erosion            %10.2f  %10.2f    %.2fx\n",
               cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }

    printf("=================================================================\n\n");

    // ── Print GPU info ───────────────────────────────────────────────────
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  |  SMs: %d  |  Mem: %.0f MB\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("Block: %dx%d  |  Grid: %dx%d\n\n",
           BLOCK_SIZE, BLOCK_SIZE, grid.x, grid.y);

    // ── Cleanup ──────────────────────────────────────────────────────────
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_out_cpu);
    free(h_out_gpu);

    return 0;
}
