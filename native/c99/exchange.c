/* EX1. One byte selects a support and a capped run of conditional rank tests.
   Integer kernels and score bounds are derived from the AXF1 reference in fixed.c. */
#include "exchange.h"
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

int axs_decode(const uint8_t *,size_t,const float *,float *);
int axg_decode(const uint8_t *,size_t,const uint8_t *,float *);
int axf_probabilities(const float *,int,uint16_t *);

static const unsigned masks[6]={3,5,6,9,10,12};

int ex1_init(struct Ex1Tables *t) {
    if (!t || axf_init(&t->geometry)) return 1;
    const struct AxfTables *g=&t->geometry;
    int n=0;
    for (int id=0;id<AXF_CODES;++id) {
        int left=g->offset[id],right=g->offset[id+1];
        if (right-left==2) {
            int a=g->member[left],b=g->member[left+1],different=0;
            for (int i=0;i<4;++i) different+=g->perm[a][i]!=g->perm[b][i];
            if (different!=2) continue;
        }
        if (n>=EX1_SUPPORTS || (n<24 && n!=id)) return 1;
        t->base[n++]=(uint8_t)id;
    }
    if (n!=EX1_SUPPORTS || t->base[EX1_RESET]!=AXF_RESET) return 1;
    for (int r=0;r<6;++r) {
        int pos[2],at=0;
        for (int j=0;j<4;++j) if (!(masks[r]&(1u<<j))) pos[at++]=6-2*j;
        int k=0;
        for (int x=0;x<256;++x) {
            int diff=((x>>pos[0])^(x>>pos[1]))&3;
            int y=x^(diff<<pos[0])^(diff<<pos[1]);
            if (y<x) continue;
            if (k>=160) return 1;
            t->pair[r][k][0]=(uint8_t)x;
            t->pair[r][k++][1]=(uint8_t)y;
        }
        if (k!=160) return 1;
    }
    return 0;
}

static int map_packet(struct AxfScratch *s,const uint8_t *raw,unsigned mask,
                      const float *features,const uint8_t *images) {
    float logits[4];
    int seen=0;
    for (int i=0;i<4;++i) {
        if (mask&(1u<<i)) {
            if (axs_decode(raw+32,3656,features+104*seen++,logits) ||
                axf_probabilities(logits,1,s->a+4*i)) return 1;
        } else for (int c=0;c<4;++c) s->a[4*i+c]=1;
        if (axg_decode(raw+3688,1256,images+64*i,logits) ||
            axf_probabilities(logits,1,s->b+4*i)) return 1;
    }
    return 0;
}

static void project(const struct Ex1Tables *t,struct AxfScratch *s,unsigned mask,
                    int id,int streak,uint8_t *out) {
    const struct AxfTables *g=&t->geometry;
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
        int64_t dot=0;
        for (int c=0;c<4;++c) dot+=(int64_t)s->a[4*i+c]*s->b[4*j+c];
        s->inner[i][j]=(mask&(1u<<i)) ? dot : 1;
    }
    for (int p=0;p<24;++p) {
        int64_t value=1;
        for (int i=0;i<4;++i) value*=s->inner[i][g->perm[p][i]];
        s->posterior[p]=value;
    }
    int rank=0;
    if (id<24) for (int p=0;p<24;++p) rank+=s->posterior[p]>=s->posterior[id];
    int k=g->offset[id+1]-g->offset[id];
    int64_t total=0;
    for (int p=0;p<24;++p) {
        if (k!=24 && (g->mask[id]&(1u<<p))) s->posterior[p]*=1+276/k;
        total+=s->posterior[p];
    }
    int best=0;
    int64_t high=INT64_MIN;
    for (int j=0;j<EX1_SUPPORTS;++j) {
        int b=t->base[j],left=g->offset[b],right=g->offset[b+1];
        int64_t sum=0;
        for (int i=left;i<right;++i) sum+=s->posterior[g->member[i]];
        int64_t gain=(2*sum-total)*(24/(right-left));
        if (gain>high) { high=gain; best=j; }
    }
    if (rank>0 && rank<=6 && best==id)
        best+=EX1_SUPPORTS+24*(streak<4?streak:3);
    out[1]=(uint8_t)best;
    out[5]=(uint8_t)streak;
    out[6]=(uint8_t)rank;
}

static int64_t mass(const uint16_t *a,int x) {
    return (int64_t)a[x>>6]*a[4+((x>>4)&3)]*a[8+((x>>2)&3)]*a[12+(x&3)];
}

static int64_t image_score(const struct AxfTables *g,const struct AxfScratch *s,int id,int x) {
    int begin=g->offset[id],end=g->offset[id+1];
    int64_t sum=s->work.table.sums[g->histogram[x]];
    if (end-begin==24) return sum;
    int64_t extra=0;
    for (int j=begin;j<end;++j)
        extra+=s->work.table.visual[g->route[g->member[j]][x]];
    return sum+(276/(end-begin))*extra;
}

static void decide(const struct Ex1Tables *t,struct AxfScratch *s,int row,
                   unsigned state,int mode,uint8_t *out) {
    const struct AxfTables *g=&t->geometry;
    int id=state<EX1_SUPPORTS ? t->base[state] : (int)(state-EX1_SUPPORTS)%24;
    int streak=state<EX1_SUPPORTS ? 0 : 1+(int)(state-EX1_SUPPORTS)/24;
    project(t,s,masks[row],id,streak,out);
    int64_t *sums=s->work.table.sums;
    memset(sums,0,sizeof(s->work.table.sums));
    for (int x=0;x<256;++x) {
        int64_t v=mass(s->b,x);
        s->work.table.visual[x]=v;
        sums[g->histogram[x]]+=v;
    }
    for (int h=0;h<35;++h) sums[h]*=g->multiplicity[h];
    /* Only 160 of 256 words represent distinct hidden-slot orbits. */
    int best=0;
    int64_t high=-1;
    for (int j=0;j<160;++j) {
        int x=t->pair[row][j][0];
        int64_t score=mass(s->a,x)*sums[g->histogram[x]];
        if (score>high) { high=score; best=j; }
    }
    int b=t->pair[row][best][0],other=t->pair[row][best][1];
    /* The audible factors are identical, so only camera terms matter. */
    int swap=other!=b && image_score(g,s,id,other)>image_score(g,s,id,b);
    out[2]=(uint8_t)b;
    out[3]=(uint8_t)other;
    out[4]=(uint8_t)(swap?other:b);
    out[7]=(uint8_t)(mode==EX1_RANK && streak==4);
    out[0]=out[4];
    if (out[7] || mode==EX1_FREE) {
        int64_t top=-1;
        for (int x=0;x<256;++x) {
            int64_t score=mass(s->a,x)*image_score(g,s,id,x);
            if (score>top) { top=score; out[0]=(uint8_t)x; }
        }
    }
}

int ex1_step(const struct Ex1Tables *t,struct AxfScratch *s,const uint8_t *raw,
             unsigned mask,const float *features,const uint8_t *images,
             unsigned state,int mode,uint8_t *out) {
    if (!t || !s || !raw || !features || !images || !out || state>=EX1_CODES ||
        mode<EX1_RANK || mode>EX1_FREE) return 1;
    int row=0;
    while (row<6 && masks[row]!=mask) ++row;
    if (row==6 || map_packet(s,raw,mask,features,images)) return 1;
    decide(t,s,row,state,mode,out);
    return 0;
}

/* Batch routines accept checked model bytes and caller-sized buffers only. */
API int ex1_batch(const uint8_t *raw,size_t size,const uint8_t *mask,const float *features,
                  const uint8_t *images,int count,int length,int mode,uint8_t *out) {
    struct Ex1Tables t;
    struct AxfScratch s;
    if (!mask || !features || !images || !out || count<1 || count>65536 ||
        length<1 || length>count || count%length || axf_contract(raw,size) || ex1_init(&t)) return 1;
    unsigned state=EX1_RESET;
    for (int i=0;i<count;++i) {
        if (!(i%length)) state=EX1_RESET;
        uint8_t *result=out+EX1_FIELDS*i;
        if (ex1_step(&t,&s,raw,mask[i],features+208*i,images+256*i,state,mode,result)) return 1;
        state=result[1];
    }
    return 0;
}

API int ex1_integers(const uint16_t *counts,const uint8_t *states,int count,int mode,uint8_t *out) {
    struct Ex1Tables t;
    struct AxfScratch s;
    if (!counts || !states || !out || count<1 || count>65536 ||
        mode<EX1_RANK || mode>EX1_FREE || ex1_init(&t)) return 1;
    for (int i=0;i<count;++i,counts+=32) {
        if (states[i]>=EX1_CODES) return 1;
        unsigned mask=0;
        for (int j=0;j<8;++j) {
            unsigned sum=0;
            for (int c=0;c<4;++c) {
                unsigned v=counts[4*j+c];
                if (v<1 || v>=512) return 1;
                sum+=v;
            }
            if (j<4 && sum==4) continue;
            if (sum!=512) return 1;
            if (j<4) mask|=1u<<j;
        }
        int row=0;
        while (row<6 && masks[row]!=mask) ++row;
        if (row==6) return 1;
        memcpy(s.a,counts,sizeof(s.a));
        memcpy(s.b,counts+16,sizeof(s.b));
        decide(&t,&s,row,states[i],mode,out+EX1_FIELDS*i);
    }
    return 0;
}
