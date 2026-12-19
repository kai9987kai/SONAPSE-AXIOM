/* Exact four-glyph calibration. Mask bit i denotes lexicographic permutation i.
   Input glyphs must be perfectly observed. A zero successor is an impossible reply.
   All per-episode state fits in the low 24 bits of a uint32_t. */
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static const uint8_t tests[7][3] = {
    {6,7,2},{2,2,3},{3,4,1},{3,6,2},
    {2,6,7},{5,6,4},{3,10,2}
};

static int op(int f, int a, int b, int mask) {
    if (f==0) return (a+b)&mask;
    if (f==1) return a^b;
    if (f==2) return a<b ? a : b;
    return a>b ? a : b;
}

static void permutations(uint8_t worlds[24][4]) {
    int n=0;
    for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) if (i!=j)
        for (int k=0; k<4; ++k) if (i!=k && j!=k) {
            worlds[n][0]=(uint8_t)i;
            worlds[n][1]=(uint8_t)j;
            worlds[n][2]=(uint8_t)k;
            worlds[n++][3]=(uint8_t)(6-i-j-k);
        }
}

/* profiles 0: three, 1: wide, 2: one_extra. Fill 4 uint8_t and 16 uint32_t.
   metadata = width, a, b, c. output[y] is the new survivor mask. */
EXPORT int axiom_question(uint32_t mask, int x, int y, int profile,
                          uint8_t *metadata, uint32_t *output) {
    if (!metadata || !output || !mask || mask>0xffffffu ||
        x<0 || x>3 || y<0 || y>3 || profile<0 || profile>2) return 1;
    int start=0, end=4;
    if (profile==1) { start=4; end=7; }
    if (profile==2 && mask==0xffffffu && x!=y) { start=5; end=6; }
    uint8_t world[24][4];
    permutations(world);
    int best=-1, best_risk=0;
    for (int q=start; q<end; ++q) {
        int distinct=0, risk=0, width=(q<4 ? 3 : 4), limit=(1<<width)-1;
        uint32_t branch[16]={0};
        for (int i=0; i<24; ++i) if (mask & (1u<<i)) {
            int a=op(world[i][x],tests[q][0],tests[q][1],limit);
            int r=op(world[i][y],a,tests[q][2],limit);
            distinct+=branch[r]==0;
            for (int j=0; j<i; ++j) if (branch[r] & (1u<<j)) {
                int same=0;
                for (int d=0; d<4; ++d) same+=world[i][d]==world[j][d];
                risk+=same*same;
            }
            branch[r]|=1u<<i;
        }
        if (distinct>best || (distinct==best && risk<best_risk)) {
            best=distinct;
            best_risk=risk;
            metadata[0]=(uint8_t)width;
            for (int d=0; d<3; ++d) metadata[d+1]=tests[q][d];
            for (int i=0; i<16; ++i) output[i]=branch[i];
        }
    }
    return 0;
}
