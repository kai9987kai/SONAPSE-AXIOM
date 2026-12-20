/* EXG1. A learned advance, hold and reset table with an integer exposure check. */
#include "exg.h"
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* ratio[0:2] gives unnormalised numerator and denominator. Return 2 for
   well-formed but excessive risk, 1 for a format error, 0 for accepted. */
API int exg_valid(const uint8_t *rule,size_t size,uint32_t *ratio) {
    if (!rule || size!=EXG_SIZE || memcmp(rule,"EXG1",4)) return 1;
    uint32_t up[5]={0},stay[5]={0};
    for (int i=0;i<4;++i) {
        up[i]=rule[i+4]>>4;
        stay[i+1]=rule[i+4]&15;
        if (up[i]==0 || up[i]>6 || stay[i+1]<3 || stay[i+1]>9 || !(stay[i+1]&1)) return 1;
    }
    stay[0]=up[0];
    uint32_t sum=0,weight=0;
    for (int j=0;j<5;++j) {
        if (up[j]>stay[j] || (j && stay[j-1]>stay[j])) return 1;
        weight=1;
        for (int k=0;k<j;++k) weight*=up[k];
        for (int k=j+1;k<5;++k) weight*=12-stay[k]+up[k];
        sum+=weight;
    }
    if (ratio) { ratio[0]=weight; ratio[1]=sum; }
    return weight*256<=sum ? 0 : 2;
}

static unsigned base(unsigned code) {
    return code<EX1_SUPPORTS ? code : (code-EX1_SUPPORTS)%24;
}

static unsigned next_code(const uint8_t *rule,unsigned state,unsigned next,unsigned rank) {
    unsigned after=base(next);
    if (!rank || after!=base(state)) return after;
    unsigned level=state<EX1_SUPPORTS ? 0 : 1+(state-EX1_SUPPORTS)/24;
    unsigned advance=level==4 ? 0 : rule[4+level]>>4;
    unsigned hold=level ? rule[3+level]&15u : advance;
    if (rank<=2*advance) ++level;
    else if (rank>2*hold) return after;
    return level ? EX1_SUPPORTS+(level-1)*24+after : after;
}

/* EX1 uses only incoming confidence for this decision. Its proposed next
   support is independent of the counter. Replace the level after scoring. */
int exg_step(const struct Ex1Tables *t,struct AxfScratch *s,const uint8_t *raw,
             const uint8_t *rule,unsigned mask,const float *features,const uint8_t *images,
             unsigned state,uint8_t *out) {
    if (exg_valid(rule,EXG_SIZE,NULL) ||
        ex1_step(t,s,raw,mask,features,images,state,EX1_RANK,out) || (out[6]&1)) return 1;
    out[1]=(uint8_t)next_code(rule,state,out[1],out[6]);
    return 0;
}

/* All input arrays are contiguous. The host validates paired file digests.
   Rows have 208 floats, 256 pixels, one mask and eight output bytes. */
API int exg_batch(const uint8_t *raw,size_t size,const uint8_t *rule,size_t rule_size,
                  const uint8_t *mask,const float *features,const uint8_t *images,
                  int count,int length,uint8_t *out) {
    struct Ex1Tables t;
    struct AxfScratch scratch;
    if (!mask || !features || !images || !out || count<1 || count>65536 ||
        length<1 || length>count || count%length || exg_valid(rule,rule_size,NULL) ||
        axf_contract(raw,size) || ex1_init(&t)) return 1;
    unsigned state=EX1_RESET;
    for (int j=0;j<count;++j) {
        if (!(j%length)) state=EX1_RESET;
        uint8_t *row=out+EX1_FIELDS*j;
        if (exg_step(&t,&scratch,raw,rule,mask[j],features+208*j,images+256*j,state,row)) return 1;
        state=row[1];
    }
    return 0;
}

/* Full transition check over 251 possible starting states, ranks 2..24,
   loss of singleton, and a change of assignment. No score inputs required. */
API int exg_check_transitions(const uint8_t *rule,size_t size,uint8_t *out) {
    if (exg_valid(rule,size,NULL) || !out) return 1;
    for (unsigned i=0;i<EX1_CODES;++i) {
        unsigned old=base(i);
        for (unsigned r=0;r<=12;++r)
            *out++=(uint8_t)next_code(rule,i,old,old<24 ? 2*r : 0);
        *out++=(uint8_t)next_code(rule,i,EX1_RESET,old<24 ? 2 : 0);
        *out++=(uint8_t)next_code(rule,i,(old+1)%24,old<24 ? 2 : 0);
    }
    return 0;
}
