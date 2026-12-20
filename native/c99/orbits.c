/* Exact group averages for four variables, four values. The calculation uses
   no observed alignment labels. The equal regime prior cancels on normalisation. */
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include "orbits.h"

void axiom_partition(struct Orbits *o) {
    memset(o,0,sizeof(*o));
    for (int k=0; k<256; ++k) {
        int counts[4]={0}, r=k, minimum=k;
        for (int i=0; i<4; ++i) {
            ++counts[r&3];
            r=(r>>2)|((r&3)<<6);
            if (r<minimum) minimum=r;
        }
        /* For length four, the first three multiplicities also determine the fourth. */
        int hist=25*counts[0]+5*counts[1]+counts[2];
        o->group[0][k]=(uint8_t)minimum;
        o->group[1][k]=(uint8_t)hist;
        ++o->size[0][minimum];
        ++o->size[1][hist];
    }
}

static int value(int k,const uint8_t *layout,const uint8_t *x) {
    int v=x[0];
    for (int j=0; j<8; ++j) {
        int b=x[j+1];
        switch ((k>>(6-2*layout[j]))&3) {
            case 0: v=(v+b)&7; break;
            case 1: v^=b; break;
            case 2: v=v<b?v:b; break;
            default: v=v>b?v:b;
        }
    }
    return v;
}

static double mass(const double *p,int k) {
    return p[k>>6]*p[4+(k>>4)%4]*p[8+(k>>2)%4]*p[12+k%4];
}

static int valid(const double *p) {
    for (int i=0; i<16; i+=4) {
        double total=0;
        for (int j=0; j<4; ++j) {
            if (!(p[i+j]>=0 && p[i+j]<=1.000000000001)) return 0;
            total+=p[i+j];
        }
        if (fabs(total-1)>1e-12) return 0;
    }
    return 1;
}

int axiom_orbits(const struct Orbits *o,const double *a,const double *b,const uint8_t *layout,
                 const uint8_t *x,double *regimes,double *y) {
    if (!o || !a || !b || !layout || !x || !regimes || !y ||
        DBL_MANT_DIG!=53 || FLT_RADIX!=2 || !valid(a) || !valid(b)) return 1;
    for (int i=0; i<8; ++i) if (layout[i]>3) return 1;
    for (int i=0; i<9; ++i) if (x[i]>7) return 1;
    double v[256], sums[2][256]={{0}}, total=0;
    memset(regimes,0,4*sizeof(*regimes));
    memset(y,0,8*sizeof(*y));
    for (int k=0; k<256; ++k) {
        v[k]=mass(b,k);
        for (int g=0; g<2; ++g) sums[g][o->group[g][k]]+=v[k];
    }
    for (int k=0; k<256; ++k) {
        double w=mass(a,k), paired=256*w*v[k], combined=w+paired;
        regimes[0]+=paired;
        regimes[3]+=w;
        for (int g=0; g<2; ++g) {
            int index=o->group[g][k];
            if (!o->size[g][index]) return 1;
            double contribution=256*w*(sums[g][index]/o->size[g][index]);
            regimes[1+g]+=contribution;
            combined+=contribution;
        }
        y[value(k,layout,x)]+=combined;
        total+=combined;
    }
    if (!(total>0) || !isfinite(total)) return 1;
    for (int i=0; i<4; ++i) regimes[i]/=total;
    for (int i=0; i<8; ++i) y[i]/=total;
    return 0;
}
