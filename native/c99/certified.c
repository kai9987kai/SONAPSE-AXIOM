/* Arithmetic is exact on four independent categorical vectors. The fixed
   denominator 65535^4 and all partial sums fit into uint64_t. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define UNIT UINT64_C(65535)
#define TOTAL (UNIT*UNIT*UNIT*UNIT)

typedef struct {
    const uint8_t *x;
    const uint8_t *layout;
    uint16_t q[16];
    uint8_t top[4];
    uint64_t lower[8];
    int visited;
} Job;

static int program(const uint8_t *x,const uint8_t *s,int code) {
    int v=x[0];
    for (int i=0; i<8; ++i) {
        int b=x[i+1], op=(code>>(6-2*s[i]))&3;
        if (op==0) v=(v+b)&7;
        else if (op==1) v^=b;
        else if (op==2) v=v<b?v:b;
        else v=v>b?v:b;
    }
    return v;
}

static void shell(Job *j,int at,int need,int code,uint64_t mass) {
    /* Lexicographic order within each Hamming shell. */
    if (!need) {
        for (int i=at; i<4; ++i) {
            code=code*4+j->top[i];
            mass*=j->q[4*i+j->top[i]];
        }
        j->lower[program(j->x,j->layout,code)]+=mass;
        ++j->visited;
        return;
    }
    for (int i=0; i<4; ++i) {
        int left=need-(i!=j->top[at]);
        if (left<=3-at) shell(j,at+1,left,4*code+i,mass*j->q[4*at+i]);
    }
}

static int resolved(Job *j,int bits,int radius,uint16_t *out,uint64_t *bounds) {
    int best=0;
    uint64_t r=TOTAL,other=0;
    for (int i=0; i<8; ++i) {
        r-=j->lower[i];
        if (j->lower[i]>j->lower[best]) best=i;
    }
    for (int i=0; i<8; ++i) if (i!=best) {
        /* Each of these sums is bounded by TOTAL because it omits the leader. */
        uint64_t upper=r+j->lower[i];
        if (j->lower[best]<upper || (j->lower[best]==upper && i<best)) return 0;
        if (upper>other) other=upper;
    }
    out[0]=(uint16_t)best;
    out[1]=(uint16_t)bits;
    out[2]=(uint16_t)radius;
    out[3]=(uint16_t)j->visited;
    bounds[0]=j->lower[best];
    bounds[1]=other;
    bounds[2]=r;
    return 1;
}

static int one(const uint16_t *p,const uint8_t *s,const uint8_t *x,int mode,
               uint16_t *out,uint64_t *bounds) {
    Job j;
    j.x=x; j.layout=s; j.visited=0;
    if (mode==2) {
        /* Independent flat loop for the exhaustive baseline. */
        memset(j.lower,0,sizeof(j.lower));
        for (int k=0; k<256; ++k) {
            uint64_t mass=(uint64_t)p[k>>6]*p[4+((k>>4)&3)]*p[8+((k>>2)&3)]*p[12+(k&3)];
            j.lower[program(x,s,k)]+=mass;
        }
        j.visited=256;
        return resolved(&j,16,4,out,bounds);
    }
    for (int bits=mode==1?16:4; bits<=16; bits*=2) {
        memset(j.lower,0,sizeof(j.lower));
        for (int a=0; a<4; ++a) {
            j.top[a]=0;
            for (int b=0; b<4; ++b) {
                int pos=a*4+b;
                j.q[pos]=(uint16_t)((p[pos]>>(16-bits))<<(16-bits));
                if (j.q[pos]>j.q[4*a+j.top[a]]) j.top[a]=(uint8_t)b;
            }
        }
        int last=bits==4 ? 0 : bits==8 ? 1 : 4;
        for (int radius=0; radius<=last; ++radius) {
            shell(&j,0,radius,0,UINT64_C(1));
            if (resolved(&j,bits,radius,out,bounds)) return 1;
        }
    }
    return 0;
}

/* Inputs p[n,4,4], layout[8], x[n,9]. Results out[n,4] and bounds[n,3].
   Caller supplies sufficient non-overlapping row-major buffers.
   mode 0 adaptive prefix, 1 exact weights with early exit, 2 exhaustive. */
API int axiom_certify(int n,const uint16_t *p,const uint8_t *layout,const uint8_t *x,
                      int mode,uint16_t *out,uint64_t *bounds) {
    if (!p || !layout || !x || !out || !bounds || n<1 || n>8192 || mode<0 || mode>2) return 1;
    for (int i=0; i<8; ++i) if (layout[i]>3) return 2;
    for (int i=0; i<n*9; ++i) if (x[i]>7) return 2;
    for (int i=0; i<16*n; i+=4) {
        uint32_t sum=(uint32_t)p[i]+p[i+1]+p[i+2]+p[i+3];
        if (sum!=65535) return 2;
    }
    for (int i=0; i<n; ++i) if (!one(p+16*i,layout,x+9*i,mode,out+4*i,bounds+3*i)) return 3;
    return 0;
}
