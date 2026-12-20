/* Speech-first decision test. See research/OPTICAL_SKIP_PROTOCOL.md.
   Scores are operator posteriors, not images or row identifiers. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include "orbits.h"

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

int axs_decode(const uint8_t *,size_t,const float *,float *);
int axg_decode(const uint8_t *,size_t,const uint8_t *,float *);

#define GUARD 1e-8

static int estimate(const double *a, int *word, double *mass, double *bound) {
    int w=0;
    double p=1., same=1., ratios[4];
    for (int j=0; j<4; ++j,a+=4) {
        double sum=0, best=-1, second=-1;
        int index=0;
        for (int i=0; i<4; ++i) {
            if (!(a[i]>=0 && a[i]<=1.000000000001)) return 1;
            sum+=a[i];
            if (a[i]>best) {
                second=best;
                best=a[i];
                index=i;
            } else if (a[i]>second) second=a[i];
        }
        if (fabs(sum-1)>1e-12) return 1;
        p*=best;
        w=4*w+index;
        double high=.99*best+.0025, ratio=(.99*second+.0025)/high;
        same*=high;
        int i=j;
        while (i>0 && ratios[i-1]<ratio) {
            ratios[i]=ratios[i-1];
            --i;
        }
        ratios[i]=ratio;
    }
    double twice=2*p*.9925*.9925*.9925*.9925;
    double worst=twice-same;
    for (int i=0; i<4; ++i) {
        twice/=397.;
        same*=ratios[i];
        double g=twice-same;
        if (g<worst) worst=g;
    }
    *word=w;
    *mass=p;
    *bound=2*p-1+768*worst;
    return 0;
}

static double refine(const struct Orbits *o,const double *a,int word,double p) {
    double g[256], sums[2][256]={{0}}, worst=1e10;
    for (int v=0; v<256; ++v) {
        double kernel=1, total=1;
        for (int j=0; j<4; ++j) {
            int shift=6-2*j, letter=(v>>shift)&3;
            kernel*=((word>>shift)&3)==letter?.9925:.0025;
            total*=.99*a[4*j+letter]+.0025;
        }
        g[v]=2*p*kernel-total;
        for (int i=0; i<2; ++i) sums[i][o->group[i][v]]+=g[v];
    }
    for (int v=0; v<256; ++v) {
        double h=g[v];
        for (int i=0; i<2; ++i) {
            int idx=o->group[i][v];
            h+=sums[i][idx]/o->size[i][idx];
        }
        if (h<worst) worst=h;
    }
    return 2*p-1+256*worst;
}

/* Exposed separately so arbitrary inputs and the rejection margins can be audited.
   margins[n,2] includes the five-term and refined signed margins respectively. */
API int axiom_margins(int n,const double *speech,double *margins) {
    if (!speech || !margins || n<1 || n>8192 || FLT_RADIX!=2 || DBL_MANT_DIG!=53) return 1;
    struct Orbits o;
    axiom_partition(&o);
    for (int i=0; i<n; ++i) {
        int w;
        double p;
        if (estimate(speech+16*i,&w,&p,margins+2*i)) return 1;
        margins[2*i+1]=refine(&o,speech+16*i,w,p);
    }
    return 0;
}

static void smooth(const float *logits,double *p) {
    double top=logits[0],total=0;
    for (int i=1; i<4; ++i) if (logits[i]>top) top=logits[i];
    for (int i=0; i<4; ++i) {
        p[i]=exp(logits[i]-top);
        total+=p[i];
    }
    for (int i=0; i<4; ++i) p[i]=.99*(p[i]/total)+.0025;
}

static int execute(int word,const uint8_t *s,const uint8_t *x) {
    int v=x[0];
    for (int i=0; i<8; ++i) {
        int b=x[i+1];
        switch ((word>>(6-2*s[i]))&3) {
            case 0: v=(v+b)&7; break;
            case 1: v^=b; break;
            case 2: v=v<b?v:b; break;
            default: v=v>b?v:b;
        }
    }
    return v;
}

/* Fixed shape C ABI. n=1..8192. layout[8], x[n,9], images[n,4,64],
   out[n,2] with (answer, route). Modes 0 full, 1 five-term, 2 plus refinement.
   Supply either smoothed[n,4,4], or a voice model with features[n,4,104].
   The caller owns and bounds the buffers and audits the pair's alphabet.
   Bytes of images in a skipped row are never read. Always validate the
   checkpoint package before use, including on calls with no optical reads. */
API int axiom_acquire(int n,int mode,const uint8_t *layout,const uint8_t *x,
                      const double *smoothed,const uint8_t *voice,size_t nv,const float *features,
                      const uint8_t *glyph,size_t ng,const uint8_t *images,uint8_t *out) {
    int live=smoothed==NULL;
    if (!layout || !x || !glyph || !images || !out || ng!=1256 || n<1 || n>8192 ||
        mode<0 || mode>2 || FLT_RADIX!=2 || DBL_MANT_DIG!=53 ||
        (live && (!voice || !features || nv!=3656)) ||
        (!live && (voice || features || nv))) return 1;
    for (int i=0; i<8; ++i) if (layout[i]>3) return 1;
    struct Orbits o;
    axiom_partition(&o);
    for (int i=0; i<n; ++i) {
        const uint8_t *values=x+9*i;
        for (int j=0; j<9; ++j) if (values[j]>7) return 1;
        double z[16],b[16],regimes[4],y[8];
        const double *a=live?z:smoothed+16*i;
        float logits[4];
        if (live) for (int j=0; j<4; ++j) {
            if (axs_decode(voice,nv,features+104*(4*i+j),logits)) return 1;
            smooth(logits,z+4*j);
        }
        if (mode) {
            double p,bound;
            int w;
            if (estimate(a,&w,&p,&bound)) return 1;
            int route=bound>GUARD ? 1 : 0;
            if (!route && mode==2 && p>.5 && refine(&o,a,w,p)>GUARD) route=2;
            if (route) {
                out[2*i]=(uint8_t)execute(w,layout,values);
                out[2*i+1]=(uint8_t)route;
                continue;
            }
        }
        for (int j=0; j<4; ++j) {
            if (axg_decode(glyph,ng,images+64*(4*i+j),logits)) return 1;
            smooth(logits,b+4*j);
        }
        if (axiom_orbits(&o,a,b,layout,values,regimes,y)) return 1;
        int best=0;
        for (int j=1; j<8; ++j) if (y[j]>y[best]) best=j;
        out[2*i]=(uint8_t)best;
        out[2*i+1]=0;
    }
    return 0;
}
