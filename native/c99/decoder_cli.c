/* Standalone AXM1 decoder. Read one whitespace-separated 16-float row at a time. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

int axiom_decode(const uint8_t *data, size_t size, const float *x, float *y);

int main(int argc, char **argv) {
    if (argc != 2) {
        fputs("Usage: axiom-decoder MODEL.axm < observations.txt\n", stderr);
        return 2;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        fputs("Could not open AXM1 package\n", stderr);
        return 2;
    }
    uint8_t packed[16385];
    size_t length = fread(packed, 1, sizeof(packed), file);
    int failed = ferror(file);
    fclose(file);
    if (failed || length == 0 || length == sizeof(packed)) {
        fputs("AXM1 package size or read error\n", stderr);
        return 2;
    }
    float row[16], logits[4];
    int state;
    while ((state = scanf("%f", &row[0])) == 1) {
        for (int i = 1; i < 16; ++i) {
            if (scanf("%f", &row[i]) != 1) {
                fputs("Expected 16 floats per observation\n", stderr);
                return 2;
            }
        }
        if (axiom_decode(packed, length, row, logits)) {
            fputs("Invalid AXM1 package or sensor values\n", stderr);
            return 2;
        }
        printf("%.9g %.9g %.9g %.9g\n", logits[0], logits[1], logits[2], logits[3]);
    }
    if (state != EOF || ferror(stdin)) {
        fputs("Invalid stream input\n", stderr);
        return 2;
    }
    return ferror(stdout) ? 2 : 0;
}
