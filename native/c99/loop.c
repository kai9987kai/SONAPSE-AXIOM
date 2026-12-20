/* C99 reference for the local planning experiment. The simulator supplies
 * observations. The controller uses only accumulated walls and the adjacent
 * gate. Forward queue search is independent of Python's reverse bitset BFS.
 */
#include <stdint.h>
#include <string.h>
#include <stddef.h>

#define SIZE 400
#define NO_CELL 65535u
enum { SOUTH, EAST, NORTH, WEST, WAIT, PICKUP };
enum { LOCAL, SIX, FOUR, STATIC_WAIT };
enum { LATCH = 24 };

static unsigned neighbour(unsigned p, unsigned d, unsigned n) {
    switch (d) {
    case SOUTH: return p+n < n*n ? p+n : NO_CELL;
    case EAST: return (p+1)%n ? p+1 : NO_CELL;
    case NORTH: return p >= n ? p-n : NO_CELL;
    default: return p%n ? p-1 : NO_CELL;
    }
}

/* Full event word: previous state, then direction, movement and discovery.
 * Bit 5 of the result marks a valid incoming state. */
unsigned ax_loop_update(unsigned input) {
    unsigned q = input & 31u, d = (input >> 5) & 3u;
    if (input >= 512 || (q && q < 4) || q > LATCH) return 0;
    if (q == LATCH) return 32 + LATCH;
    if (!(input & 128)) return 32;
    if ((input & 256) || !q || ((q + 2) % 4 != d)) return 36 + d;
    return 32 + (q >= 20 ? LATCH : (q/4 + 1)*4+d);
}

/* Timing driver. Return a checksum to keep the work observable. */
uint64_t ax_loop_batch(const uint16_t *inputs, unsigned count, unsigned repeats) {
    uint64_t total = 0;
    if (!inputs || count > 65536 || repeats > 65536) return 0;
    for (unsigned r=0; r<repeats; ++r)
        for (unsigned k=0; k<count; ++k)
            total += ax_loop_update(inputs[k]);
    return total;
}

static unsigned decide(unsigned pos, unsigned goal, unsigned n, const uint8_t *wall,
                       unsigned gate, unsigned fallback) {
    uint16_t queue[SIZE];
    uint8_t initial[SIZE];
    unsigned head = 0, end = 1;
    memset(initial, 255, n*n);
    queue[0] = (uint16_t)pos;
    initial[pos] = WAIT;
    while (head < end) {
        unsigned from = queue[head++];
        for (unsigned d=0; d<4; ++d) {
            unsigned to = neighbour(from, d, n);
            if (to == NO_CELL || initial[to] != 255 || wall[to] || (!fallback && to == gate))
                continue;
            unsigned first = from == pos ? d : initial[from];
            if (to == goal) return neighbour(pos, first, n) == gate ? WAIT : first;
            initial[to] = (uint8_t)first;
            queue[end++] = (uint16_t)to;
        }
    }
    return WAIT;
}

/* Internal harness. Requires n*n wall cells, 6 stops (including start and
 * depot), one period, limit action slots and six result entries. */
int ax_loop_run(unsigned n, unsigned limit, unsigned mode, const uint8_t *walls,
                const uint16_t *stops, unsigned period, const uint16_t *track,
                uint8_t *tape, uint16_t *result) {
    if (!walls || !stops || !track || !tape || !result || n < 5 || n > 20 ||
        !limit || limit > 50*n || mode > STATIC_WAIT || period < 2 || period > 2*n-2)
        return -1;
    for (unsigned i=0; i<6; ++i)
        if (stops[i] >= n*n || walls[stops[i]]) return -2;
    for (unsigned i=0; i<period; ++i)
        if (track[i] >= n*n || walls[track[i]]) return -3;
    unsigned pos = stops[0], cargo = 0, count = 0, moves = 0, tick = 0;
    unsigned detected = 0, streak = 0, last = WAIT, done = 0;
    uint8_t observed[SIZE] = {0};
    while (tick < limit && !done) {
        unsigned local = NO_CELL, gate = track[tick%period], target = stops[cargo+1];
        for (unsigned d=0; d<4; ++d) {
            unsigned seen = neighbour(pos, d, n);
            if (seen == NO_CELL) continue;
            if (seen == gate) local = gate;
            if (walls[seen] && !observed[seen]) {
                observed[seen] = 1;
                ++count;
                streak = 0;
            }
        }
        unsigned action = PICKUP;
        if (pos == target && cargo < 4) {
            ++cargo;
        } else {
            action = decide(pos, target, n, observed, local, detected || mode == STATIC_WAIT);
            if (action < WAIT) {
                pos = neighbour(pos, action, n);
                if (pos == NO_CELL || walls[pos] || pos == gate) return -4;
                ++moves;
            }
        }
        tape[tick++] = (uint8_t)action;
        if (!detected && (mode == FOUR || mode == SIX)) {
            if (action >= WAIT) streak = 0;
            else if (streak && ((action + 2) % 4 == last)) ++streak;
            else streak = 1;
            last = action;
            if (streak == (mode == FOUR ? 4u : 6u)) detected = tick;
        }
        done = cargo == 4 && pos == stops[5];
    }
    result[0] = (uint16_t)done;
    result[1] = (uint16_t)tick;
    result[2] = (uint16_t)moves;
    result[3] = (uint16_t)cargo;
    result[4] = (uint16_t)count;
    result[5] = (uint16_t)detected;
    return 0;
}
