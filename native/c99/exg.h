#ifndef AXIOM_EXG_H
#define AXIOM_EXG_H
#include "exchange.h"
#ifdef _WIN32
#define EXG_API __declspec(dllexport)
#else
#define EXG_API
#endif

/* EXG1 is a 20-byte sidecar to an unmodified AXF1 model. The host verifies
   both file digests. All controls accepted by this API meet the 1/256 limit. */
enum { EXG_SIZE=20 };
EXG_API int exg_valid(const uint8_t *rule,size_t size,uint32_t *ratio);
int exg_step(const struct Ex1Tables *t,struct AxfScratch *s,const uint8_t *raw,
             const uint8_t *rule,unsigned mask,const float *features,const uint8_t *images,
             unsigned state,uint8_t *out);
#endif
