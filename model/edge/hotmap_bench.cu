/* Hot-pixel-testen (Murphy et al. 2016, første steg) på Jetson Nano-GPU-en, samme regning som Hotmap i run_pipeline.py
 * (main-checkouten), som tok tiden på CPU-en med numpy.
 *
 * Inn: artifacts/hotmap/test_swir.npy fra export_hotmap.py, (504, 3, 512, 512) uint16, B8A/B11/B12 i DN (refleksjon x 10 000)
 * ved 10 m. Per patch:
 *   io     : les patchen fra fila inn i låst vertsminne (run_pipeline.py leser fra mmap)
 *   h2d    : 1.5 MB uint16 til GPU-en
 *   hot    : én tråd per 40 m-piksel (128 x 128): DN -> refleksjon, testen på de 4 x 4 10 m-pikslene, andel varme
 *   score  : én blokk, én tråd per ~1 km-celle (5 x 5 celler à 25 x 25 px): snitt av andelen, største snitt = patch-score
 *   d2h    : andelskartet (128 x 128) og scoren tilbake, som motorenes "prob" og "patch_score"
 * Hvert steg synkroniseres og tidtas med vertsklokka, som trees_bench.cu.
 *
 * Bygg: nvcc -O3 -arch=sm_53 -o hotmap_bench_gpu hotmap_bench.cu
 * Kjør: ./hotmap_bench_gpu <test_swir.npy> <n> [repetisjoner] [utmappe]  -> <utmappe>/out_hotmap_gpu.f32, timing_hotmap_gpu.csv
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define S 512                  /* 10 m-piksler per side */
#define H 128                  /* 40 m-piksler per side */
#define CELL 25
#define NC (H / CELL)          /* 5 celler per side, som 128 // 25 i Python */
#define RATIO 1.4f
#define MIN_B12 0.15f
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6; }

__global__ void k_hot(const unsigned short *x, float *share) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= H || j >= H) return;
    const unsigned short *b8a = x, *b11 = x + S * S, *b12 = x + 2 * S * S;
    int n = 0;
    for (int di = 0; di < 4; di++)
        for (int dj = 0; dj < 4; dj++) {
            int k = (4 * i + di) * S + 4 * j + dj;
            float r8 = b8a[k] * 1e-4f, r11 = b11[k] * 1e-4f, r12 = b12[k] * 1e-4f;
            n += (r12 / (r11 + 1e-6f) >= RATIO) & (r12 / (r8 + 1e-6f) >= RATIO) & (r12 >= MIN_B12);
        }
    share[i * H + j] = n / 16.0f;
}

__global__ void k_score(const float *share, float *score) {
    __shared__ float m[NC * NC];
    int c = threadIdx.x, ci = c / NC, cj = c % NC;
    float s = 0;
    for (int i = 0; i < CELL; i++)
        for (int j = 0; j < CELL; j++) s += share[(ci * CELL + i) * H + cj * CELL + j];
    m[c] = s / (CELL * CELL);
    __syncthreads();
    if (c == 0) { float b = m[0]; for (int k = 1; k < NC * NC; k++) b = fmaxf(b, m[k]); *score = b; }
}

/* hopper over .npy-hodet og returnerer posisjonen til dataene */
static long npy_data_offset(FILE *f) {
    unsigned char h[10];
    if (fread(h, 1, 10, f) != 10 || memcmp(h, "\x93NUMPY", 6)) { fprintf(stderr, "ikke .npy\n"); exit(1); }
    long len = h[8] | (h[9] << 8);
    if (h[6] >= 2) { unsigned char e[2]; if (fread(e, 1, 2, f) != 2) exit(1); len = h[8] | (h[9] << 8) | (e[0] << 16) | (e[1] << 24); return 12 + len; }
    return 10 + len;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "bruk: %s <test_swir.npy> <n> [repetisjoner] [utmappe]\n", argv[0]); return 1; }
    const char *path = argv[1], *out = argc > 4 ? argv[4] : ".";
    int n = atoi(argv[2]), reps = argc > 3 ? atoi(argv[3]) : 1;
    size_t nb = 3 * S * S * sizeof(unsigned short);
    unsigned short *h_x, *d_x; float *h_share, *h_score, *d_share, *d_score;
    CK(cudaHostAlloc(&h_x, nb, 0)); CK(cudaHostAlloc(&h_share, 4 * H * H, 0)); CK(cudaHostAlloc(&h_score, 4, 0));
    CK(cudaMalloc(&d_x, nb)); CK(cudaMalloc(&d_share, 4 * H * H)); CK(cudaMalloc(&d_score, 4));
    dim3 blk(16, 16), grd(H / 16, H / 16);
    char p[1024];
    snprintf(p, sizeof p, "%s/out_hotmap_gpu.f32", out); FILE *fo = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/timing_hotmap_gpu.csv", out); FILE *ft = fopen(p, "w");
    if (!fo || !ft) { perror(p); return 1; }
    fprintf(ft, "patch,io_ms,h2d_ms,hot_ms,score_ms,d2h_ms\n");

    /* oppvarming: første kjernekall bærer CUDA-oppstart */
    k_hot<<<grd, blk>>>(d_x, d_share); k_score<<<1, NC * NC>>>(d_share, d_score); CK(cudaDeviceSynchronize());

    double tstart = now(); long done = 0;
    for (int r = 0; r < reps; r++) {
        FILE *f = fopen(path, "rb"); if (!f) { perror(path); return 1; }
        long off = npy_data_offset(f);
        fseek(f, off, SEEK_SET);
        for (int k = 0; k < n; k++) {
            double t0 = now();
            if (fread(h_x, 1, nb, f) != nb) { fprintf(stderr, "kort fil\n"); return 1; }
            double t1 = now();
            CK(cudaMemcpy(d_x, h_x, nb, cudaMemcpyHostToDevice));
            double t2 = now();
            k_hot<<<grd, blk>>>(d_x, d_share); CK(cudaDeviceSynchronize());
            double t3 = now();
            k_score<<<1, NC * NC>>>(d_share, d_score); CK(cudaDeviceSynchronize());
            double t4 = now();
            CK(cudaMemcpy(h_share, d_share, 4 * H * H, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_score, d_score, 4, cudaMemcpyDeviceToHost));
            double t5 = now();
            if (r == reps - 1) {
                fwrite(h_score, 4, 1, fo);
                fprintf(ft, "%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", k, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4);
            }
            done++;
        }
        fclose(f);
    }
    fclose(fo); fclose(ft);
    printf("ferdig: %ld patcher på %.3f s -> %s/timing_hotmap_gpu.csv\n", done, (now() - tstart) / 1e3, out);
    return 0;
}
