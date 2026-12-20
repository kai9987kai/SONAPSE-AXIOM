/* Dynamic-obstacle comparison. Reuse the original independent forward BFS.
   The state array is one byte except for the optional base-three bank.
   No allocator, prediction of gate position, seed or observation log. */
#include "loop.c"

enum { BASE, LOOP6, YIELD, FIRST, STREAK, COUNT, HYBRID, BANK };

static int memory_ok(unsigned m, unsigned z, const uint8_t *state) {
    unsigned q = state[0];
    if (m == BANK) {
        for (unsigned i=0; i<z; i+=5) {
            unsigned bound = 1;
            for (unsigned k=i; k<i+5 && k<z; ++k) bound *= 3;
            if (q == 255) {
                if (i && state[i/5]) return 0;
            } else if (state[i/5] >= bound) return 0;
        }
        return 1;
    }
    return q == 255 || q <= 2*z || (m == HYBRID && q >= 2*z+2 && q <= 4*z);
}

/* 255 in the event field means no contact. Returns -1 for invalid inputs. */
int ax_contact_update(unsigned mode, unsigned n, uint8_t *state, unsigned len,
                      unsigned event, unsigned clear) {
    unsigned z = 3*n;
    if (mode < FIRST || mode > BANK || n < 5 || n > 20 || !state ||
        len != (mode == BANK ? (z+4)/5 : 1) || (event >= z && event != 255) ||
        clear > 1 || !memory_ok(mode, z, state)) return -1;
    if (state[0] == 255) return 1;
    if (clear) memset(state, 0, len);
    if (event == 255) return 0;
    unsigned q = state[0], new_q = q;
    if (mode == BANK) {
        const unsigned places[5] = {1, 3, 9, 27, 81};
        unsigned idx = event/5, bit = places[event%5];
        if ((state[idx]/bit)%3 < 2) {
            state[idx] = (uint8_t)(state[idx]+bit);
            return 0;
        }
        memset(state, 0, len);
        new_q = 255;
    } else if (mode == COUNT || q > 2*z) {
        unsigned max = mode == COUNT ? 2*z : 4*z;
        new_q = q == max ? 255 : q+1;
    } else if (!q) {
        new_q = event+1;
    } else {
        unsigned two = q > z, stored = q - two*z;
        if (stored == event+1) new_q = two ? 255 : q+z;
        else if (mode == HYBRID) new_q = 2*z+two+2;
        else if (mode == STREAK) new_q = event+1;
    }
    state[0] = (uint8_t)new_q;
    return new_q == 255;
}

/* The host allocates outputs for the deadline and eight terminal values.
   A valid episode has a connected set of targets and a vertical track. */
int ax_contact_run(unsigned n, unsigned limit, unsigned mode, const uint8_t *walls,
                   const uint16_t *stops, unsigned period, const uint16_t *track,
                   uint8_t *tape, uint16_t *results) {
    if (!walls || !stops || !track || !tape || !results || n < 5 || n > 20 ||
        !limit || limit > 50*n || mode > BANK || period < 2 || period > 2*n-2)
        return -1;
    for (unsigned i=0; i<6; ++i)
        if (stops[i] >= n*n || walls[stops[i]]) return -2;
    for (unsigned i=0; i<period; ++i)
        if (track[i] >= n*n || walls[track[i]] || track[i]%n != track[0]%n) return -3;
    uint8_t known[SIZE] = {0}, snapshot[12] = {0};
    const unsigned len = mode == BANK ? (3*n+4)/5 : 1;
    unsigned pos=stops[0], cargo=0, tick=0, moves=0, count=0, when=0, searches=0, senses=0;
    while (tick < limit) {
        unsigned gate=NO_CELL, changed=0, target=stops[cargo+1], action=PICKUP;
        for (unsigned d=0; d<4; ++d) {
            unsigned p = neighbour(pos,d,n);
            if (p == NO_CELL) continue;
            if (p == track[tick%period]) {
                gate = p;
                ++senses;
            }
            if (walls[p] && !known[p]) {
                known[p] = 1;
                ++count;
                changed = 1;
            }
        }
        if (cargo < 4 && pos == target) {
            ++cargo;
            if (!when) memset(snapshot, 0, len);
        } else if (mode < FIRST) {
            action = decide(pos, target, n, known, gate, when || mode == YIELD);
            ++searches;
        } else {
            action = decide(pos, target, n, known, NO_CELL, 0);
            ++searches;
            unsigned contact = gate != NO_CELL && action < WAIT && neighbour(pos,action,n) == gate;
            unsigned symbol = contact ? 3*(pos/n) + 1 + pos%n - gate%n : 255;
            int active = ax_contact_update(mode, n, snapshot, len, symbol, changed);
            if (active < 0) return -4;
            if (active && !when) when = tick+1;
            if (contact) {
                action = WAIT;
                if (!active) {
                    action = decide(pos, target, n, known, gate, 0);
                    ++searches;
                }
            }
        }
        if (action < WAIT) {
            pos = neighbour(pos, action, n);
            if (pos == NO_CELL || walls[pos] || pos == gate) return -5;
            ++moves;
        }
        tape[tick++] = (uint8_t)action;
        if (mode == LOOP6 && !when) {
            unsigned word = snapshot[0] + 256*changed + (action<WAIT ? 128+32*action : 0);
            unsigned out = ax_loop_update(word);
            if (out < 32) return -6;
            snapshot[0] = (uint8_t)(out-32);
            if (snapshot[0] == LATCH) when = tick;
        }
        if (cargo == 4 && pos == stops[5]) break;
    }
    results[0] = (uint16_t)(cargo == 4 && pos == stops[5]);
    results[1] = (uint16_t)tick;
    results[2] = (uint16_t)moves;
    results[3] = (uint16_t)cargo;
    results[4] = (uint16_t)count;
    results[5] = (uint16_t)when;
    results[6] = (uint16_t)searches;
    results[7] = (uint16_t)senses;
    return 0;
}
