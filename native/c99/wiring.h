#ifndef AXIOM_WIRING_H
#define AXIOM_WIRING_H
#include <stdint.h>

enum { AXW_EVENTS = 311, AXW_LEVELS = 7, AXW_STATES = 899375, AXW_FULL = 0xffffff };

struct Wiring {
    uint16_t edge[24];
    uint8_t perm[24][4];
    uint32_t events[AXW_EVENTS];
};
struct Menu {
    uint32_t parent, child[AXW_EVENTS], offset[AXW_EVENTS];
    int count;
};
struct Chain {
    uint32_t masks[AXW_LEVELS]; /* largest to smallest */
    int size;
};

int axw_init(struct Wiring *w);
uint32_t axw_event(const struct Wiring *w, uint16_t allowed);
int axw_nodes(const struct Wiring *w, uint32_t set);
int axw_menu(const struct Wiring *w, struct Menu *tmp, uint32_t parent);
int axw_unrank(const struct Wiring *w, struct Menu *tmp, int cache, uint32_t code, struct Chain *path);
int axw_rank(const struct Wiring *w, struct Menu *tmp, int cache, const struct Chain *path, uint32_t *code);
int axw_update(const struct Wiring *w, uint32_t event, uint8_t code[3], uint32_t *best);
uint32_t axw_ordinal(const struct Wiring *w, uint16_t allowed, uint8_t state[8]);
#endif
