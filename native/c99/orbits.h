#ifndef AXIOM_ORBITS_H
#define AXIOM_ORBITS_H
#include <stdint.h>

struct Orbits { uint8_t group[2][256],size[2][256]; };
void axiom_partition(struct Orbits *o);
/* Initialise o once with axiom_partition. Use non-overlapping arrays.
   a and b each have 16 double values, grouped as four probabilities per variable.
   layout[8] and x[9] specify the expression. regimes[4] and y[8] are outputs. */
int axiom_orbits(const struct Orbits *o,const double *a,const double *b,const uint8_t *layout,
                 const uint8_t *x,double *regimes,double *y);
#endif
