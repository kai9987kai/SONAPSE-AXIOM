/* Standalone AXIOM speech + handwriting engine. See docs/SENSORS.md. */
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "orbits.h"

int axs_decode(const uint8_t *,size_t,const float *,float *);
int axg_decode(const uint8_t *,size_t,const uint8_t *,float *);
int axiom_parallel(int,const double *,const uint8_t *,const uint8_t *,int,uint8_t *,double *);

static int load(const char *name,uint8_t *raw,size_t size) {
    FILE *f=fopen(name,"rb");
    if (!f) return 1;
    int valid=fread(raw,1,size,f)==size && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    return !valid;
}

/* Decimal, whitespace-separated records. Bound work and memory even on
   invalid streams. Empty input still validates the two binary packages. */
static int number(char **s,int max,int integer,double *v) {
    char *start=*s,*end;
    while (*start && isspace((unsigned char)*start)) ++start;
    size_t len=strspn(start,integer?"0123456789":"-+.0123456789Ee");
    if (!len || len>31 || (start[len] && !isspace((unsigned char)start[len]))) return 1;
    errno=0;
    double x=strtod(start,&end);
    if (errno || !isfinite(x) || end!=start+len || x>max || x<(integer?0:-max)) return 1;
    *s=end;
    *v=x;
    return 0;
}

static int integers(char **s,int n,int max,uint8_t *data) {
    for (int i=0; i<n; ++i) {
        double x;
        if (number(s,max,1,&x)) return 1;
        data[i]=(uint8_t)x;
    }
    return 0;
}

static int best(const double *p,int n) {
    int k=0;
    for (int j=1; j<n; ++j) if (p[j]>p[k]) k=j;
    return k;
}

static void softmax(const float *logits,double *p,int smooth) {
    double top=logits[0],total=0;
    for (int j=1; j<4; ++j) if (logits[j]>top) top=logits[j];
    for (int j=0; j<4; ++j) {
        p[j]=exp(logits[j]-top);
        total+=p[j];
    }
    for (int j=0; j<4; ++j) {
        p[j]/=total;
        if (smooth) p[j]=.99*p[j]+.0025;
    }
}

static int run(int mode,const uint8_t *voice,const uint8_t *glyph,const struct Orbits *o,char *s) {
    uint8_t layout[8],x[9],image[64];
    float z[104],logits[4];
    double a[16],b[16],p[16];
    if (mode && (integers(&s,8,3,layout) || integers(&s,9,7,x))) return 1;
    for (int i=0; i<(mode?4:1); ++i) {
        for (int k=0; k<104; ++k) {
            double v;
            if (number(&s,32,0,&v)) return 1;
            z[k]=(float)v;
        }
        if (axs_decode(voice,3656,z,logits)) return 1;
        softmax(logits,a+4*i,mode);
    }
    if (mode) for (int i=0; i<4; ++i) {
        if (integers(&s,64,16,image) || axg_decode(glyph,1256,image,logits)) return 1;
        softmax(logits,b+4*i,1);
    }
    while (*s && isspace((unsigned char)*s)) ++s;
    if (*s) return 1;
    if (!mode) {
        printf("%d",best(a,4)+voice[5]);
        for (int i=0; i<4; ++i) printf(" %.17g",a[i]);
    } else if (mode==1) {
        uint8_t decision[2];
        double bounds[2];
        for (int j=0; j<16; j+=4) {
            double total=0;
            for (int i=j; i<j+4; ++i) {
                p[i]=a[i]*b[i];
                total+=p[i];
            }
            for (int i=j; i<j+4; ++i) p[i]/=total;
        }
        if (axiom_parallel(1,p,layout,x,4,decision,bounds)) return 1;
        printf("%u %u %.17g %.17g",(unsigned)decision[0],(unsigned)decision[1],bounds[0],bounds[1]);
    } else {
        double regimes[4],y[8];
        if (axiom_orbits(o,a,b,layout,x,regimes,y)) return 1;
        printf("%d",best(y,8));
        for (int i=0; i<4; ++i) printf(" %.17g",regimes[i]);
        for (int i=0; i<8; ++i) printf(" %.17g",y[i]);
    }
    putchar('\n');
    return fflush(stdout)!=0;
}

int main(int argc,char **argv) {
    int mode=-1;
    if (argc==3 && !strcmp(argv[1],"voice")) mode=0;
    if (argc==4 && !strcmp(argv[1],"bind")) mode=1;
    if (argc==4 && !strcmp(argv[1],"orbit")) mode=2;
    if (mode<0) {
        fputs("usage: axiom-sensors voice MODEL.axs | bind|orbit MODEL.axs MODEL.axg\n",stderr);
        return 2;
    }
    uint8_t voice[3656],glyph[1256],image[64]={0};
    float z[104]={0},logits[4];
    if (load(argv[2],voice,sizeof(voice)) || axs_decode(voice,sizeof(voice),z,logits)) return 2;
    if (mode && (load(argv[3],glyph,sizeof(glyph)) || axg_decode(glyph,sizeof(glyph),image,logits))) return 2;
    struct Orbits o;
    axiom_partition(&o);
    char line[32768];
    for (;;) {
        size_t n=0;
        int c;
        while ((c=getchar())!=EOF && c!='\n') {
            if (!c || n>=sizeof(line)-1) return 2;
            line[n++]=(char)c;
        }
        if (ferror(stdin)) return 2;
        if (!n && c==EOF) return 0;
        line[n]=0;
        if (run(mode,voice,glyph,&o,line)) return 2;
        if (c==EOF) return 0;
    }
}
