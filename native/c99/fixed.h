#ifndef AXIOM_FIXED_H
#define AXIOM_FIXED_H
#include <stdint.h>
#include <stddef.h>

/* AXF1. The only value passed from one step to the next is a uint8_t.
   Geometry is shared and immutable. All temporary scores belong to a caller. */
enum { AXF_BYTES=4976, AXF_RESET=250, AXF_CODES=251, AXF_MEMBERS=840,
       AXF_DIRECT=0, AXF_HISTOGRAM=1, AXF_GUARDED=2 };
struct AxfTables {
    uint32_t mask[AXF_CODES];
    uint16_t offset[AXF_CODES+1];
    uint8_t member[AXF_MEMBERS];
    uint8_t perm[24][4], route[24][256];
    uint8_t histogram[256], multiplicity[35];
};
struct AxfScratch {
    uint16_t a[16], b[16], weight[24];
    int64_t inner[4][4], posterior[24];
    union {
        struct {
            int64_t visual[256], sums[35];
        } table;
        struct {
            int64_t high[24], competitor[24];
            uint8_t leader[24];
        } proof;
    } work;
};
int axf_init(struct AxfTables *t);
int axf_contract(const uint8_t *raw, size_t size);
/* Decode checked model buffer. The caller verifies its SHA-256 digest
   once, before processing any samples. See fixed_cli.c for a complete host.
   features[208], images[256], out[6] = word,next,strict,candidate,mass,upper.
   The last four fields are defined only for AXF_GUARDED. */
int axf_step(const struct AxfTables *t, struct AxfScratch *s, const uint8_t *raw,
             unsigned mask, const float *features, const uint8_t *images,
             unsigned state, int mode, int64_t *out);
#endif
