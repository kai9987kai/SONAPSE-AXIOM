/* Portable C99 AXM1 packed sensor decoder and unsigned 3-bit operators. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(_WIN32)
#define AX_PUBLIC __declspec(dllexport)
#else
#define AX_PUBLIC
#endif

static float read_f32(const uint8_t *p) {
    uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int layer(const uint8_t *data, size_t size, size_t *offset, int bits,
                 int per_row, int n, int m, const float *x, float *y, int relu) {
    const size_t scales = per_row ? (size_t)n : 1;
    const size_t packed = ((size_t)n * (size_t)m * (size_t)bits + 7) / 8u;
    const size_t length = 4 * (scales + (size_t)n) + packed;
    if (length > size - *offset) return -1;
    const uint8_t *base = data + *offset;
    const uint8_t *bias = base + 4 * scales;
    const uint8_t *weights = bias + 4 * n;
    const int top = 1 << (bits - 1);
    for (int i = 0; i < n; ++i) {
        const float scale = read_f32(base + (per_row ? 4 * i : 0));
        float acc = read_f32(bias + 4 * i);
        if (!isfinite(scale) || scale <= 0 || !isfinite(acc)) return -1;
        for (int j = 0; j < m; ++j) {
            const int position = (i * m + j) * bits;
            const int code = (weights[position / 8] >> (position % 8)) & ((1 << bits) - 1);
            const int q = (code ^ top) - top;
            if (q == -top) return -1;
            acc += ((float)q * scale) * x[j];
        }
        if (!isfinite(acc)) return -1;
        y[i] = relu && acc < 0 ? 0 : acc;
    }
    *offset += length;
    return 0;
}

AX_PUBLIC int axiom_decode(const uint8_t *data, size_t size, const float *x, float *y) {
    if (sizeof(float) != 4 || size < 8 || memcmp(data, "AXM1", 4) != 0 || data[4] != 1)
        return -1;
    const int n = data[5], bits = data[6], rows = data[7];
    if (n < 1 || n > 128 || (bits != 2 && bits != 4 && bits != 8) || rows > 1) return -1;
    for (int i = 0; i < 16; ++i) {
        if (!isfinite(x[i])) return -1;
    }
    float hidden[128];
    size_t offset = 8;
    if (layer(data, size, &offset, bits, rows, n, 16, x, hidden, 1)
        || layer(data, size, &offset, bits, rows, 4, n, hidden, y, 0)) return -1;
    return offset == size ? 0 : -1;
}

AX_PUBLIC int axiom_reference(int symbol, int a, int b) {
    if (a < 0 || a > 7 || b < 0 || b > 7) return -1;
    switch (symbol) {
    case 0: return (a + b) & 7;
    case 1: return a ^ b;
    case 2: return a < b ? a : b;
    case 3: return a > b ? a : b;
    default: return -1;
    }
}
