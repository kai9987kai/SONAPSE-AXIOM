/* AXT1 adapter for binary 32x32 sources. Use 64 block counts with AXG1.
   Non-overlapping buffers: 6 bytes, n*1024 input bytes, n*64 output bytes. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int axiom_align(const uint8_t *raw, size_t len, const uint8_t *images,
                       int n, uint8_t *counts) {
    static const int widths[7]={14,18,20,22,26,30,32};
    if (!raw || len!=6 || memcmp(raw,"AXT1",4) || raw[4]!=1 || raw[5]>=126 ||
        !images || !counts || n<1 || n>4096) return 1;
    for (int i=0; i<n*1024; ++i) if (images[i]>1) return 2;
    int k=raw[5], w=widths[k/18], h=28+4*((k/9)%2);
    int s=6*((k/3)%3-1), shift=2*(k%3-1);
    int16_t source[1024];
    for (int y=0; y<32; ++y) for (int x=0; x<32; ++x) {
        int dy=2*y-31, dx=2*x-31-2*shift;
        int a=dx*h-s*dy+w*h, b=dy+h;
        int idx=-1;
        /* Reject negative numerators before division (C truncates towards zero). */
        if (a>=0 && a<2*w*h && b>=0 && b<2*h) idx=32*((b*16)/h)+(a*16)/(w*h);
        source[((y/4)*8+x/4)*16+(y%4)*4+x%4]=(int16_t)idx;
    }
    for (int j=0; j<n; ++j) for (int i=0; i<64; ++i) {
        int value=0;
        for (int d=0; d<16; ++d) {
            int idx=source[16*i+d];
            if (idx>=0) value+=images[1024*j+idx];
        }
        counts[j*64+i]=(uint8_t)value;
    }
    return 0;
}
