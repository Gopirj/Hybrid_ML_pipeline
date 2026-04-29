/*
 * infer.c – Standalone C inference engine for the Hybrid-Conv MNIST model.
 *
 * Usage:
 *   gcc -O2 -o infer infer.c -lm
 *   ./infer weights.bin sample_images.bin
 *
 * Implements:
 *   conv2d (from conv2d.c logic, inlined here for a single-file build)
 *   BatchNorm2d (inference: (x - mean) / sqrt(var+eps) * gamma + beta)
 *   BatchNorm1d (same)
 *   ReLU, MaxPool2d(2×2, stride=2), Flatten
 *   Linear
 *   Dropout (identity at inference)
 *   Softmax + argmax
 *
 * weights.bin format – see export_weights.py
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ═══════════════════════════════════════════════════════════════════════════
 *  Tensor helper
 * ═══════════════════════════════════════════════════════════════════════════*/

typedef struct {
    char     name[64];
    uint32_t ndim;
    uint32_t shape[4];
    uint32_t nelems;
    float   *data;
} Tensor;

typedef struct {
    Tensor  *tensors;
    int      count;
} Weights;

/* ───────────────────────────────────────────────────────────────────────────
 *  Load weights.bin
 * ──────────────────────────────────────────────────────────────────────────*/
static Weights load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

    char magic[4];
    fread(magic, 1, 4, f);
    if (memcmp(magic, "WBIN", 4) != 0) {
        fprintf(stderr, "Bad magic in %s\n", path); exit(1);
    }
    uint32_t version, num_tensors;
    fread(&version,     4, 1, f);
    fread(&num_tensors, 4, 1, f);

    Weights w;
    w.count   = (int)num_tensors;
    w.tensors = (Tensor*)malloc(sizeof(Tensor) * w.count);

    for (int i = 0; i < w.count; i++) {
        Tensor *t = &w.tensors[i];
        fread(t->name, 1, 64, f);
        fread(&t->ndim, 4, 1, f);
        fread(t->shape, 4, 4, f);   /* 4 × uint32 regardless of ndim */
        fread(&t->nelems, 4, 1, f);
        t->data = (float*)malloc(sizeof(float) * t->nelems);
        fread(t->data, 4, t->nelems, f);
    }
    fclose(f);
    printf("[infer] Loaded %d tensors from %s\n", w.count, path);
    return w;
}

static float *find_tensor(const Weights *w, const char *name) {
    for (int i = 0; i < w->count; i++)
        if (strcmp(w->tensors[i].name, name) == 0)
            return w->tensors[i].data;
    fprintf(stderr, "[infer] tensor '%s' not found!\n", name);
    exit(1);
}

static void free_weights(Weights *w) {
    for (int i = 0; i < w->count; i++) free(w->tensors[i].data);
    free(w->tensors);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Layer implementations  (all operate on raw float arrays, row-major)
 * ═══════════════════════════════════════════════════════════════════════════*/

/* Helper macro */
#define IDX4(a,b,c,d, B,C,D) ((a)*(B)*(C)*(D)+(b)*(C)*(D)+(c)*(D)+(d))

/* ── 2-D convolution (single sample, N=1) ─────────────────────────────────*/
static float *conv2d(const float *x, const float *weight, const float *bias,
                     int C_in, int H, int W,
                     int C_out, int KH, int KW,
                     int stride, int padding)
{
    int H_out = (H + 2*padding - KH) / stride + 1;
    int W_out = (W + 2*padding - KW) / stride + 1;
    float *out = (float*)calloc(C_out * H_out * W_out, sizeof(float));

    for (int co = 0; co < C_out; co++) {
        float b = bias ? bias[co] : 0.0f;
        for (int oh = 0; oh < H_out; oh++) {
            for (int ow = 0; ow < W_out; ow++) {
                float acc = b;
                for (int ci = 0; ci < C_in; ci++) {
                    for (int kh = 0; kh < KH; kh++) {
                        for (int kw = 0; kw < KW; kw++) {
                            int ih = oh * stride - padding + kh;
                            int iw = ow * stride - padding + kw;
                            if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                            acc += x     [IDX4(0, ci, ih, iw, C_in, H,  W )] *
                                   weight[IDX4(co, ci, kh, kw, C_in, KH, KW)];
                        }
                    }
                }
                out[IDX4(0, co, oh, ow, C_out, H_out, W_out)] = acc;
            }
        }
    }
    return out;
}

/* ── BatchNorm2d (inference) ──────────────────────────────────────────────*/
static void batchnorm2d(float *x, const float *gamma, const float *beta,
                        const float *mean, const float *var,
                        int C, int H, int W, float eps)
{
    for (int c = 0; c < C; c++) {
        float g = gamma[c], b = beta[c];
        float m = mean[c];
        float s = sqrtf(var[c] + eps);
        for (int h = 0; h < H; h++)
            for (int w = 0; w < W; w++) {
                int idx = c * H * W + h * W + w;
                x[idx]  = g * (x[idx] - m) / s + b;
            }
    }
}

/* ── BatchNorm1d (inference) ──────────────────────────────────────────────*/
static void batchnorm1d(float *x, const float *gamma, const float *beta,
                        const float *mean, const float *var,
                        int F, float eps)
{
    for (int i = 0; i < F; i++)
        x[i] = gamma[i] * (x[i] - mean[i]) / sqrtf(var[i] + eps) + beta[i];
}

/* ── ReLU (in-place) ──────────────────────────────────────────────────────*/
static void relu(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

/* ── MaxPool2d (2×2, stride=2) ────────────────────────────────────────────*/
static float *maxpool2(const float *x, int C, int H, int W) {
    int H_out = H / 2, W_out = W / 2;
    float *out = (float*)malloc(sizeof(float) * C * H_out * W_out);
    for (int c = 0; c < C; c++)
        for (int oh = 0; oh < H_out; oh++)
            for (int ow = 0; ow < W_out; ow++) {
                float m = -1e30f;
                for (int kh = 0; kh < 2; kh++)
                    for (int kw = 0; kw < 2; kw++) {
                        float v = x[c * H * W + (oh*2+kh)*W + (ow*2+kw)];
                        if (v > m) m = v;
                    }
                out[c * H_out * W_out + oh * W_out + ow] = m;
            }
    return out;
}

/* ── Linear ───────────────────────────────────────────────────────────────*/
static float *linear(const float *x, const float *w, const float *b,
                     int in_f, int out_f)
{
    /* weight shape: [out_f, in_f] */
    float *out = (float*)malloc(sizeof(float) * out_f);
    for (int o = 0; o < out_f; o++) {
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_f; i++)
            acc += w[o * in_f + i] * x[i];
        out[o] = acc;
    }
    return out;
}

/* ── Softmax ──────────────────────────────────────────────────────────────*/
static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); s += x[i]; }
    for (int i = 0; i < n; i++)   x[i] /= s;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Full forward pass – mirrors MnistCNN in train.py
 * ═══════════════════════════════════════════════════════════════════════════*/
static int forward(const float *img, const Weights *w) {
    /* ── Block 1: CustomConv2d(1→16,3×3,pad=1) → BN2d → ReLU → MaxPool ── */
    float *x1 = conv2d(img,
                       find_tensor(w, "conv1.weight"),
                       find_tensor(w, "conv1.bias"),
                       1, 28, 28,   16, 3, 3, 1, 1);

    batchnorm2d(x1,
                find_tensor(w, "bn1.weight"),
                find_tensor(w, "bn1.bias"),
                find_tensor(w, "bn1.running_mean"),
                find_tensor(w, "bn1.running_var"),
                16, 28, 28, 1e-5f);

    relu(x1, 16 * 28 * 28);

    float *p1 = maxpool2(x1, 16, 28, 28);   /* → 16×14×14 */
    free(x1);

    /* ── Block 2: CustomConv2d(16→32,3×3,pad=1) → BN2d → ReLU → MaxPool ─*/
    float *x2 = conv2d(p1,
                       find_tensor(w, "conv2.weight"),
                       find_tensor(w, "conv2.bias"),
                       16, 14, 14,   32, 3, 3, 1, 1);
    free(p1);

    batchnorm2d(x2,
                find_tensor(w, "bn2.weight"),
                find_tensor(w, "bn2.bias"),
                find_tensor(w, "bn2.running_mean"),
                find_tensor(w, "bn2.running_var"),
                32, 14, 14, 1e-5f);

    relu(x2, 32 * 14 * 14);

    float *p2 = maxpool2(x2, 32, 14, 14);   /* → 32×7×7 */
    free(x2);

    /* ── Flatten → 32*7*7 = 1568 ──────────────────────────────────────── */
    int flat = 32 * 7 * 7;   /* 1568 */

    /* ── FC1: Linear(1568→256) → BN1d → ReLU ────────────────────────────*/
    float *fc1out = linear(p2,
                           find_tensor(w, "fc1.weight"),
                           find_tensor(w, "fc1.bias"),
                           flat, 256);
    free(p2);

    batchnorm1d(fc1out,
                find_tensor(w, "bn3.weight"),
                find_tensor(w, "bn3.bias"),
                find_tensor(w, "bn3.running_mean"),
                find_tensor(w, "bn3.running_var"),
                256, 1e-5f);

    relu(fc1out, 256);
    /* Dropout → identity at inference */

    /* ── FC2: Linear(256→10) ─────────────────────────────────────────────*/
    float *logits = linear(fc1out,
                           find_tensor(w, "fc2.weight"),
                           find_tensor(w, "fc2.bias"),
                           256, 10);
    free(fc1out);

    /* ── Print logits, softmax, prediction ──────────────────────────────*/
    printf("  logits: [");
    for (int i = 0; i < 10; i++)
        printf("%7.4f%s", logits[i], i < 9 ? ", " : "]\n");

    softmax(logits, 10);
    int pred = 0;
    float best = logits[0];
    for (int i = 1; i < 10; i++) if (logits[i] > best) { best = logits[i]; pred = i; }

    printf("  probs:  [");
    for (int i = 0; i < 10; i++)
        printf("%6.4f%s", logits[i], i < 9 ? ", " : "]\n");
    printf("  pred=%d  conf=%.2f%%\n", pred, best * 100.0f);

    free(logits);
    return pred;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  Load sample images (raw float32, shape [N, 1, 28, 28])
 *  Written by export_weights.py alongside weights.bin
 * ═══════════════════════════════════════════════════════════════════════════*/
typedef struct { float *data; int *labels; int n; } Samples;

static Samples load_samples(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }

    uint32_t n;
    fread(&n, 4, 1, f);

    int pix = 28 * 28;
    Samples s;
    s.n      = (int)n;
    s.data   = (float*)malloc(sizeof(float) * n * pix);
    s.labels = (int*)  malloc(sizeof(int)   * n);

    for (uint32_t i = 0; i < n; i++) {
        fread(&s.data[i * pix], sizeof(float), pix, f);
        uint32_t lbl;
        fread(&lbl, 4, 1, f);
        s.labels[i] = (int)lbl;
    }
    fclose(f);
    printf("[infer] Loaded %d samples from %s\n", s.n, path);
    return s;
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  main
 * ═══════════════════════════════════════════════════════════════════════════*/
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s weights.bin sample_images.bin\n", argv[0]);
        return 1;
    }

    Weights w = load_weights(argv[1]);
    Samples s = load_samples(argv[2]);

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║         Standalone C Inference Engine – MNIST            ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    int correct = 0;
    for (int i = 0; i < s.n; i++) {
        printf("─── Sample %2d  (true label = %d) ───\n", i, s.labels[i]);
        int pred = forward(&s.data[i * 28 * 28], &w);
        if (pred == s.labels[i]) { correct++; printf("  [MATCH ✓]\n"); }
        else                     { printf("  [MISMATCH ✗  expected %d]\n", s.labels[i]); }
        printf("\n");
    }

    printf("══════════════════════════════════════════════════════════\n");
    printf("  Results: %d / %d correct\n", correct, s.n);
    printf("══════════════════════════════════════════════════════════\n");

    free(s.data); free(s.labels);
    free_weights(&w);
    return 0;
}
