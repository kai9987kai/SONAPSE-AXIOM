/* AXK1 bounded Gaussian kernel classifier. No allocation or unaligned reads.
   Caller supplies 16 byte coordinates and four non-overlapping double scores. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static double scale(const uint8_t *p) {
    uint32_t bits=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
    float f;
    memcpy(&f,&bits,sizeof(bits));
    return (double)f;
}

EXPORT int axiom_pen(const uint8_t *raw, size_t size, const uint8_t *xy,
                     double *scores, int *digit) {
    if (!raw || !xy || !scores || !digit || sizeof(float)!=4 || FLT_RADIX!=2 ||
        FLT_MANT_DIG!=24 || size<8 || memcmp(raw,"AXK1",4) || raw[4]!=1 ||
        (raw[5]!=0 && raw[5]!=6)) return 1;
    int n=raw[6]+256*raw[7];
    if (n<1 || n>256 || size!=(size_t)(24+20*n)) return 1;
    const uint8_t *points=raw+8, *s=points+16*n, *w=s+16;
    double sc[4], y[4]={0};
    for (int k=0; k<4; ++k) {
        sc[k]=scale(s+4*k);
        if (!(sc[k]>=1e-20 && sc[k]<=2)) return 2;
    }
    for (int j=0; j<16; ++j) if (xy[j]>100) return 3;
    for (int i=0; i<n; ++i) {
        int dist=0;
        for (int j=0; j<16; ++j) {
            int x=points[i*16+j], d=x-xy[j];
            if (x>100) return 2;
            dist+=d*d;
        }
        double value=exp(-0.00005*dist);
        for (int k=0; k<4; ++k) {
            int coeff=w[4*i+k];
            if (coeff==128) return 2;
            if (coeff>127) coeff-=256;
            double weight=coeff*sc[k];
            if (fabs(weight)>128) return 2;
            y[k]+=value*weight;
        }
    }
    int best=0;
    for (int k=0; k<4; ++k) {
        scores[k]=y[k];
        if (y[k]>y[best]) best=k;
    }
    *digit=raw[5]+best;
    return 0;
}
