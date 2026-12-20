#ifndef AXIOM_EXCHANGE_H
#define AXIOM_EXCHANGE_H
#include "fixed.h"

/* EX1 reuses the frozen AXF1 sensor files. Persisted AXF1 codes are incompatible. */
enum { EX1_RESET=154, EX1_SUPPORTS=155, EX1_CODES=251, EX1_FIELDS=8,
       EX1_RANK=0, EX1_STRICT=1, EX1_FREE=2 };
struct Ex1Tables {
    struct AxfTables geometry;
    uint8_t base[EX1_SUPPORTS], pair[6][160][2];
};

int ex1_init(struct Ex1Tables *t);
/* Caller checks the AXF1 digest and contract before any step, as in exchange_cli.c.
   features[208], images[256], out[8] = word,next,frame,twin,strict,streak,rank,exception.
   rank is zero when the incoming support is not a singleton. */
int ex1_step(const struct Ex1Tables *t,struct AxfScratch *s,const uint8_t *raw,
             unsigned mask,const float *features,const uint8_t *images,
             unsigned state,int mode,uint8_t *out);
#endif
