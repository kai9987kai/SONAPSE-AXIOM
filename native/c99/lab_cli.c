/* Standalone local AXIOM specialist. See docs/NATIVE_LAB.md.
   Command-line files are fixed-size binary models. Standard input is text. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

int axiom_align(const uint8_t *, size_t, const uint8_t *, int, uint8_t *);
int axiom_pen(const uint8_t *, size_t, const uint8_t *, double *, int *);
int axiom_annotate(int, int, int (*)(int,int,int,int,int,void *), void *, int *);
int axg_decode(const uint8_t *, size_t, const uint8_t *, float *);
int axiom_question(uint32_t, int, int, int, uint8_t *, uint32_t *);
int axiom_switch(int,int,int,double,const double *,const double *,double *,double *,double *,double *);

static int read_small(const char *name, uint8_t *buf, size_t max) {
    FILE *f=fopen(name,"rb");
    if (!f) return -1;
    size_t got=fread(buf,1,max,f);
    int ended=fgetc(f)==EOF && !ferror(f);
    fclose(f);
    return ended ? (int)got : -1;
}

static int integer(int max) {
    char token[16];
    int n=scanf("%15s",token);
    if (n==EOF && !ferror(stdin)) return -2;
    if (n!=1 || !*token || strlen(token)>8 || strspn(token,"0123456789")!=strlen(token)) return -1;
    long x=strtol(token,NULL,10);
    return x>max ? -1 : (int)x;
}

static int request(int i,int j,int a,int b,int c,void *user) {
    (void)user;
    printf("? %d %d %d %d %d\n",i,j,a,b,c);
    fflush(stdout);
    return integer(7);
}

static int annotation(void) {
    int labels[4096];
    for (;;) {
        int n=integer(4096);
        if (n==-2) return 0;
        int limit=integer(4096);
        if (axiom_annotate(n,limit,request,NULL,labels)<0) return 2;
        putchar('=');
        for (int i=0; i<n; ++i) printf(" %d",labels[i]);
        putchar('\n');
        fflush(stdout);
    }
}

/* Diagnostic: all columns of the 126 linear maps, ASCII A..Q = 0..16. */
static int basis(void) {
    uint8_t image[32*1024], counts[32*64];
    uint8_t adapter[6]={'A','X','T','1',1,0};
    for (int k=0; k<126; ++k) {
        adapter[5]=(uint8_t)k;
        for (int row=0; row<1024; row+=32) {
            memset(image,0,sizeof(image));
            for (int i=0; i<32; ++i) image[1025*i+row]=1;
            if (axiom_align(adapter,6,image,32,counts)) return 2;
            for (int j=0; j<32*64; ++j) counts[j]+='A';
            if (fwrite(counts,1,sizeof(counts),stdout)!=sizeof(counts)) return 2;
        }
    }
    return 0;
}

static int question(void) {
    for (;;) {
        int profile=integer(2);
        if (profile==-2) return 0;
        int mask=integer(0xffffff);
        int a=integer(3);
        int b=integer(3);
        uint8_t info[4];
        uint32_t branches[16];
        if (profile<0 || mask<=0 || a<0 || b<0 ||
            axiom_question((uint32_t)mask,a,b,profile,info,branches)) return 2;
        for (int i=0; i<4; ++i) printf("%u ",(unsigned)info[i]);
        for (int i=0; i<16; ++i) printf("%u%c",(unsigned)branches[i],i==15?'\n':' ');
        fflush(stdout);
    }
}

static int classify(const char *model, const char *view) {
    uint8_t checkpoint[1256], adapter[6], image[1024], blocks[64];
    float logits[4];
    int size=read_small(model,checkpoint,sizeof(checkpoint));
    if (size<8 || read_small(view,adapter,sizeof(adapter))!=6) return 2;
    memset(image,0,sizeof(image));
    if (axiom_align(adapter,6,image,1,blocks) || axg_decode(checkpoint,(size_t)size,blocks,logits)) return 2;
    for (;;) {
        char pixels[1026];
        int n=scanf("%1025s",pixels);
        if (n==EOF && !ferror(stdin)) return 0;
        if (n!=1 || strlen(pixels)!=1024 || strspn(pixels,"01")!=1024) return 2;
        for (int j=0; j<1024; ++j) image[j]=(uint8_t)(pixels[j]-'0');
        if (axiom_align(adapter,6,image,1,blocks) ||
            axg_decode(checkpoint,(size_t)size,blocks,logits)) return 2;
        int best=0;
        double p[4], total=0;
        for (int j=1; j<4; ++j) if (logits[j]>logits[best]) best=j;
        for (int j=0; j<4; ++j) {
            p[j]=exp((double)logits[j]-logits[best]);
            total+=p[j];
        }
        printf("%d",best);
        for (int j=0; j<4; ++j) printf(" %.17g",p[j]/total);
        putchar('\n');
        fflush(stdout);
    }
}

static int pen(const char *file) {
    uint8_t checkpoint[5144], xy[16]={0};
    double scores[4];
    int digit, size=read_small(file,checkpoint,sizeof(checkpoint));
    if (size<8 || axiom_pen(checkpoint,(size_t)size,xy,scores,&digit)) return 2;
    for (;;) {
        for (int i=0; i<16; ++i) {
            int x=integer(100);
            if (!i && x==-2) return 0;
            if (x<0) return 2;
            xy[i]=(uint8_t)x;
        }
        if (axiom_pen(checkpoint,(size_t)size,xy,scores,&digit)) return 2;
        printf("%d",digit);
        for (int i=0; i<4; ++i) printf(" %.17g",scores[i]);
        putchar('\n');
        fflush(stdout);
    }
}

static int stream(void) {
    const double rate[3]={.05,.30,1.};
    double state[12], ctx[4], mode[3], obs[4], logz;
    for (int i=0; i<12; ++i) state[i]=1./12;
    for (;;) {
        for (int i=0; i<4; ++i) {
            char token[66], *end;
            int n=scanf("%65s",token);
            if (i==0 && n==EOF && !ferror(stdin)) return 0;
            if (n!=1 || strlen(token)>64) return 2;
            obs[i]=strtod(token,&end);
            if (end==token || *end || !isfinite(obs[i])) return 2;
        }
        if (axiom_switch(1,3,4,.01,rate,obs,state,ctx,mode,&logz)) return 2;
        for (int i=0; i<4; ++i) printf("%.17g ",ctx[i]);
        for (int i=0; i<3; ++i) printf("%.17g ",mode[i]);
        printf("%.17g\n",logz);
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    int result;
    if (argc==2 && !strcmp(argv[1],"ask")) result=question();
    else if (argc==2 && !strcmp(argv[1],"annotate")) result=annotation();
    else if (argc==2 && !strcmp(argv[1],"basis")) result=basis();
    else if (argc==2 && !strcmp(argv[1],"filter")) result=stream();
    else if (argc==3 && !strcmp(argv[1],"pen")) result=pen(argv[2]);
    else if (argc==4 && !strcmp(argv[1],"classify")) result=classify(argv[2],argv[3]);
    else {
        fputs("Usage: axiom-lab ask | annotate | basis | filter | classify glyph.axg adapter.axt | pen pen.axk\n",stderr);
        return 2;
    }
    return result || ferror(stdout) ? 2 : 0;
}
