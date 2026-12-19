/* Build alongside glyph.c. Input rows are length, operands, then the image bytes. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int axg_run(const uint8_t *,size_t,const uint8_t *,const uint8_t *,int,int,int,double *);

static int number(int limit) {
    char token[16], *end;
    int result = scanf("%15s", token);
    if (result == EOF && !ferror(stdin)) return -2;
    if (result != 1 || strlen(token)>2 || strspn(token,"0123456789")!=strlen(token)) return -1;
    long value = strtol(token,&end,10);
    return *end || value<0 || value>limit ? -1 : (int)value;
}

int main(int argc, char **argv) {
    if (argc!=2 && (argc!=3 || strcmp(argv[2],"--hard"))) {
        fputs("Usage: glyph MODEL.axg [--hard] < tasks.txt\n",stderr);
        return 2;
    }
    FILE *f=fopen(argv[1],"rb");
    if (!f) return 2;
    uint8_t raw[1257], images[8*64], operands[9];
    size_t length=fread(raw,1,sizeof(raw),f);
    int failed=ferror(f);
    fclose(f);
    if (failed || length<8 || length>=sizeof(raw)) return 2;
    for (;;) {
        int n=number(8);
        if (n==-2) break;
        if (n<1) return 2;
        for (int i=0; i<=n; ++i) {
            int val=number(7);
            if (val<0) return 2;
            operands[i]=(uint8_t)val;
        }
        for (int i=0; i<n*64; ++i) {
            int val=number(16);
            if (val<0) return 2;
            images[i]=(uint8_t)val;
        }
        double scores[8];
        if (axg_run(raw,length,images,operands,n,1,argc==3,scores)) return 2;
        for (int i=0; i<8; ++i) printf("%.17g%c",scores[i],i==7 ? '\n' : ' ');
    }
    return ferror(stdout) ? 2 : 0;
}
