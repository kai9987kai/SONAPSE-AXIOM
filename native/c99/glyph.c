/* AXG1 reader and eight-state posterior executor. No heap or external model assets. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static float binary32(const uint8_t *p) {
    uint32_t u = p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
    float value;
    memcpy(&value, &u, sizeof(value));
    return value;
}

/* All offsets are bounded by exact size checks on the fixed 64-16-4 topology. */
static int affine(const uint8_t *block, int bits, int rows, int cols, const float *x, float *out) {
    const uint8_t *weights = block + 8*rows;
    const int high = 1 << (bits-1);
    for (int i=0; i<rows; ++i) {
        float scale = binary32(block+4*i);
        float value = binary32(block+4*(rows+i));
        if (!(scale > 0 && scale <= 100) || !isfinite(value) || fabsf(value)>100) return -1;
        for (int j=0; j<cols; ++j) {
            int at = (i*cols+j)*bits;
            int u = (weights[at/8] >> (at%8)) & ((1<<bits)-1);
            int q = (u^high)-high;
            float weight = q*scale;
            if (q == -high || fabsf(weight)>100) return -1;
            value += weight*x[j];
        }
        out[i] = rows==16 && value<0 ? 0 : value;
    }
    return 0;
}

API int axg_decode(const uint8_t *raw, size_t length, const uint8_t *image, float *logits) {
    if (!raw || !image || !logits || sizeof(float)!=4 || FLT_RADIX!=2 || FLT_MANT_DIG!=24 ||
        length<8 || memcmp(raw,"AXG1",4)!=0 || raw[4]!=1 || raw[5]!=16 || raw[7]!=1) return -1;
    int bits = raw[6];
    if ((bits!=2 && bits!=4 && bits!=8) || length!=(size_t)(168+136*bits)) return -1;
    float x[64], hidden[16];
    for (int i=0; i<64; ++i) {
        if (image[i]>16) return -1;
        x[i] = image[i]/16.f;
    }
    if (affine(raw+8,bits,16,64,x,hidden)) return -1;
    return affine(raw+136+128*bits,bits,4,16,hidden,logits);
}

static int step(int state, int operand, int symbol) {
    if (symbol == 0) return (state+operand)&7;
    if (symbol == 1) return state^operand;
    if (symbol == 2) return state<operand ? state : operand;
    return state>operand ? state : operand;
}

/* Each row has n contiguous 64-byte images and n+1 operands.
   The caller allocates count*(n*64), count*(n+1) and count*8 elements respectively.
   hard=1 executes argmax symbols. hard=0 sums all possible paths. */
API int axg_run(const uint8_t *raw, size_t length, const uint8_t *images, const uint8_t *operands,
                int n, int count, int hard, double *outputs) {
    if (!images || !operands || !outputs || n<1 || n>8 || count<1 || count>65536 ||
        (hard!=0 && hard!=1)) return -1;
    for (int b=0; b<count; ++b) {
        const uint8_t *x = operands+b*(n+1);
        for (int i=0; i<=n; ++i) if (x[i]>7) return -1;
        double mass[8]={0};
        mass[x[0]]=1.0;
        for (int k=0; k<n; ++k) {
            float logits[4];
            if (axg_decode(raw,length,images+(b*n+k)*64,logits)) return -1;
            int best=0;
            for (int i=1; i<4; ++i) if (logits[i]>logits[best]) best=i;
            double p[4], total=0, next[8]={0};
            for (int i=0; i<4; ++i) {
                p[i]=hard ? (i==best) : exp((double)logits[i]-(double)logits[best]);
                total+=p[i];
            }
            for (int s=0; s<8; ++s) {
                for (int i=0; i<4; ++i) next[step(s,x[k+1],i)]+=mass[s]*(p[i]/total);
            }
            memcpy(mass,next,sizeof(mass));
        }
        memcpy(outputs+8*b,mass,sizeof(mass));
    }
    return 0;
}
