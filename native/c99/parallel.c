/* Four shared symbols, eight unsigned three-bit operations. C99 with binary64
   and FP contraction disabled. No dynamically loaded code or external tables. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef uint64_t Word;
typedef struct { Word add, arithmetic, minimum, maximum; } Masks;

static int apply(int v,int b,int op) {
    if (op==0) return (v+b)&7;
    if (op==1) return v^b;
    if (op==2) return v<b?v:b;
    return v>b?v:b;
}

static int scalar(const uint8_t *x,const uint8_t *layout,int code) {
    int v=x[0];
    for (int j=0; j<8; ++j) v=apply(v,x[j+1],(code>>(6-2*layout[j]))&3);
    return v;
}

static Word expand(int u) { return UINT64_C(0)-(Word)(u&1); }

/* One column per world. Masks depend only on the variable index and lane. */
static void compile_masks(Masks masks[4][4]) {
    memset(masks,0,16*sizeof(Masks));
    for (int v=0; v<4; ++v) for (int i=0; i<256; ++i) {
        Masks *m=&masks[v][i/64];
        int op=(i>>(6-2*v))&3;
        Word bit=UINT64_C(1)<<(i%64);
        if (!op) m->add|=bit;
        if (op<=1) m->arithmetic|=bit;
        if (op==2) m->minimum|=bit;
        if (op==3) m->maximum|=bit;
    }
}

static void step(Word bits[3],int right,const Masks *m) {
    Word x=bits[0], y=bits[1], z=bits[2];
    Word a=expand(right), b=expand(right>>1), c=expand(right>>2);
    Word gt=x&~a;
    gt=(y&~b)|(~(y^b)&gt);
    gt=(z&~c)|(~(z^c)&gt);
    Word replace=(gt&m->minimum)|(~gt&m->maximum);
    Word carry=x&a, next=(y&b)|((y^b)&carry);
    bits[0]=x^(a&m->arithmetic)^((x^a)&replace);
    bits[1]=y^(b&m->arithmetic)^((y^b)&replace)^(carry&m->add);
    bits[2]=z^(c&m->arithmetic)^((z^c)&replace)^(next&m->add);
}

static void bitsliced(const uint8_t *x,const uint8_t *layout,Masks m[4][4],uint8_t *result) {
    for (int g=0; g<4; ++g) {
        Word bits[3]={expand(x[0]),expand(x[0]>>1),expand(x[0]>>2)};
        for (int j=0; j<8; ++j) step(bits,x[j+1],&m[layout[j]][g]);
        for (int k=0; k<64; ++k) {
            result[64*g+k]=(uint8_t)(((bits[0]>>k)&1)|(((bits[1]>>k)&1)<<1)|(((bits[2]>>k)&1)<<2));
        }
    }
}

/* Exhaust the one-step state, operand, symbol-selection mask and bit lane. */
API int axiom_step_check(void) {
    Masks masks[4][4];
    compile_masks(masks);
    int checked=0;
    for (int a=0; a<8; ++a) for (int b=0; b<8; ++b)
        for (int v=0; v<4; ++v) for (int g=0; g<4; ++g) {
            Word bits[3]={expand(a),expand(a>>1),expand(a>>2)};
            step(bits,b,&masks[v][g]);
            for (int k=0; k<64; ++k) {
                int value=0;
                for (int d=0; d<3; ++d) value|=(int)((bits[d]>>k)&1)<<d;
                int op=((g*64+k)>>(6-2*v))&3;
                if (value!=apply(a,b,op)) return -1;
                ++checked;
            }
        }
    return checked;
}

/* Resolve a numerical near-tie using the reference's exact summation order.
   Append new variables on the right and release them on their last use. */
static void reference_order(const double *p,const uint8_t *layout,const uint8_t *x,double *score) {
    int active[4], last[4]={0}, size=0,groups=1;
    double a[2048]={0},b[2048], *state=a,*next=b;
    for (int i=0; i<8; ++i) last[layout[i]]=i;
    state[x[0]]=1.;
    for (int i=0; i<8; ++i) {
        int v=layout[i], at=0;
        while (at<size && active[at]!=v) ++at;
        int fresh=at==size, keep=i<last[v];
        int right=fresh ? 1 : 1<<(2*(size-1-at));
        int n=fresh ? (keep ? 4*groups : groups) : (keep ? groups : groups/4);
        memset(next,0,(size_t)n*8*sizeof(double));
        for (int k=0; k<8*groups; ++k) {
            int g=k/8;
            for (int j=0; j<(fresh?4:1); ++j) {
                int op=fresh?j:(g/right)%4;
                int dest=fresh ? (keep ? 4*g+j : g) : (keep ? g : (g/(4*right))*right+g%right);
                double mass=fresh ? state[k]*p[4*v+j] : state[k];
                next[8*dest+apply(k%8,x[i+1],op)]+=mass;
            }
        }
        if (fresh && keep) active[size++]=v;
        if (!fresh && !keep) {
            --size;
            for (int j=at; j<size; ++j) active[j]=active[j+1];
        }
        double *swap=state;
        state=next; next=swap; groups=n;
    }
    memcpy(score,state,8*sizeof(double));
}

static int top(const double *v) {
    int i=0;
    for (int j=1; j<8; ++j) if (v[j]>v[i]) i=j;
    return i;
}

static double rival(const double *v,int best) {
    double x=0;
    for (int j=0; j<8; ++j) if (j!=best && v[j]>x) x=v[j];
    return x;
}

/* mode 0 scalar, 1 lookup, 2 bit planes, 3 majority then lookup, 4 majority
   then bit planes. decisions[n,2] holds winner and route (0 all, 1 majority,
   2 reference near-tie). bounds[n,2] holds leader and next best masses for a
   full evaluation, or a lower and upper estimate for the fast majority route.
   Caller supplies non-overlapping p[n,4,4], layout[8], x[n,9], outputs. */
API int axiom_parallel(int n,const double *p,const uint8_t *layout,const uint8_t *x,
                      int mode,uint8_t *decisions,double *bounds) {
    if (!p || !layout || !x || !decisions || !bounds || n<1 || n>8192 || mode<0 || mode>4 ||
        FLT_RADIX!=2 || DBL_MANT_DIG!=53) return 1;
    for (int i=0; i<8; ++i) if (layout[i]>3) return 2;
    for (int i=0; i<9*n; ++i) if (x[i]>7) return 2;
    uint8_t lookup[8][32], indices[8][256];
    Masks masks[4][4];
    if (mode==2 || mode==4) compile_masks(masks);
    if (mode==1 || mode==3) {
        for (int a=0; a<8; ++a) for (int k=0; k<32; ++k) lookup[a][k]=(uint8_t)apply(k/4,a,k%4);
        for (int j=0; j<8; ++j) for (int k=0; k<256; ++k)
            indices[j][k]=(uint8_t)((k>>(6-2*layout[j]))&3);
    }
    for (int row=0; row<n; ++row,p+=16,x+=9,decisions+=2,bounds+=2) {
        int code=0;
        double majority=1.;
        for (int j=0; j<16; j+=4) {
            double sum=0;
            int best=0;
            for (int i=0; i<4; ++i) {
                double v=p[j+i];
                if (!(v>=0 && v<=1.000000000001)) return 3;
                sum+=v;
                if (v>p[j+best]) best=i;
            }
            if (fabs(sum-1)>1e-12) return 3;
            code=code*4+best;
            majority*=p[j+best];
        }
        if (mode>=3 && majority>.500000001) {
            decisions[0]=(uint8_t)scalar(x,layout,code);
            decisions[1]=1;
            bounds[0]=majority-1e-10; bounds[1]=1.-majority+1e-10;
            continue;
        }
        uint8_t values[256];
        if (mode==0) {
            for (int k=0; k<256; ++k) values[k]=(uint8_t)scalar(x,layout,k);
        } else if (mode==1 || mode==3) {
            memset(values,x[0],256);
            for (int j=0; j<8; ++j) for (int k=0; k<256; ++k)
                values[k]=lookup[x[j+1]][4*values[k]+indices[j][k]];
        } else {
            bitsliced(x,layout,masks,values);
        }
        double left[16],right[16],score[8]={0};
        for (int i=0; i<16; ++i) {
            left[i]=p[i/4]*p[4+i%4];
            right[i]=p[8+i/4]*p[12+i%4];
        }
        for (int k=0; k<256; ++k) score[values[k]]+=left[k/16]*right[k%16];
        int best=top(score);
        decisions[1]=0;
        if (score[best]-rival(score,best)<1e-9) {
            reference_order(p,layout,x,score);
            best=top(score); decisions[1]=2;
        }
        decisions[0]=(uint8_t)best;
        bounds[0]=score[best]; bounds[1]=rival(score,best);
    }
    return 0;
}
