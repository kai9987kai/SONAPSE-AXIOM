/* AXS1. Fixed 104-24-4 topology. IEEE binary32 model and activation arithmetic. */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static float unpack32(const uint8_t *p) {
    uint32_t u = p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
    float v;
    memcpy(&v,&u,sizeof(v));
    return v;
}

static int layer(const uint8_t *p,int rows,int cols,const float *x,float *y) {
    const uint8_t *weights=p+8*rows;
    for (int i=0; i<rows; ++i) {
        float scale=unpack32(p+4*i), bias=unpack32(p+4*(i+rows));
        if (!(scale>0 && scale<=100) || !isfinite(bias) || fabsf(bias)>100) return 1;
        float sum=0;
        for (int j=0; j<cols; ++j) {
            int q=weights[i*cols+j];
            if (q==128) return 1;
            if (q>128) q-=256;
            float w=q*scale;
            if (fabsf(w)>100) return 1;
            sum+=w*x[j];
        }
        sum+=bias;
        y[i]=rows==24 && sum<0 ? 0 : sum;
    }
    return 0;
}

/* x[104] is the time-major array of 8x13 temporal means, out[4] are logits.
   The header carries the alphabet offset in byte 5. */
int axs_decode(const uint8_t *raw,size_t n,const float *x,float *out) {
    if (!raw || !x || !out || n!=3656 || sizeof(float)!=4 || FLT_RADIX!=2 || FLT_MANT_DIG!=24 ||
        memcmp(raw,"AXS1",4) || raw[4]!=1 || (raw[5]!=0 && raw[5]!=6) ||
        raw[6]!=24 || raw[7]!=8) return 1;
    float z[104],hidden[24];
    for (int j=0; j<104; ++j) {
        float mean=unpack32(raw+8+4*j), sd=unpack32(raw+424+4*j);
        if (!isfinite(x[j]) || fabsf(x[j])>32 || !isfinite(mean) ||
            fabsf(mean)>100 || !(sd>=.0001f && sd<=100)) return 1;
        z[j]=(x[j]-mean)/sd;
    }
    if (layer(raw+840,24,104,z,hidden)) return 1;
    return layer(raw+3528,4,24,hidden,out);
}
