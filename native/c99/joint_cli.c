/* AXJ1 conditional stream. Build with glyph.c, voice.c and orbits.c.
   skip.c is included once here to share the audited internal decision helpers. */
#include "skip.c"
#include <ctype.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

static int digest_ok(uint8_t *raw,size_t body) {
    uint8_t sum[32];
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg=NULL;
    BCRYPT_HASH_HANDLE hash=NULL;
    int ok=BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,NULL,0)==0 &&
        BCryptCreateHash(alg,&hash,NULL,0,NULL,0,0)==0 &&
        BCryptHashData(hash,raw,(ULONG)body,0)==0 &&
        BCryptFinishHash(hash,sum,sizeof(sum),0)==0;
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg,0);
    if (!ok) return 0;
#else
    unsigned int size=0;
    if (EVP_Digest(raw,body,sum,&size,EVP_sha256(),NULL)!=1 || size!=sizeof(sum)) return 0;
#endif
    return memcmp(sum,raw+body,32)==0;
}

static int checkpoint(const char *path,uint8_t *raw,size_t *ng) {
    FILE *f=fopen(path,"rb");
    if (!f) return 1;
    size_t n=fread(raw,1,4992,f);
    int ok=fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if (!ok || n<48 || (raw[7]!=0 && raw[7]!=6)) return 1;
    unsigned bits=raw[43];
    if (bits!=2 && bits!=4 && bits!=8) return 1;
    *ng=168+136*bits;
    uint8_t contract[48]={'A','X','J','1',1,1,1,0,72,14,0,0,0,1,2,3,0,1,2,3,
         0,1,2,3,0,1,2,3,1,1,1,1,1,100,3,8,13,24,8,8,16,16,8,0,4,4,1,8};
    contract[7]=raw[7];
    contract[10]=(uint8_t)*ng;
    contract[11]=(uint8_t)(*ng>>8);
    for (int i=0; i<4; ++i) contract[12+i]=(uint8_t)(raw[7]+i);
    contract[43]=(uint8_t)bits;
    if (n!=48+3656+*ng+32 || memcmp(contract,raw,48) || !digest_ok(raw,n-32) ||
        raw[48+5]!=raw[7] || raw[48+3656+6]!=bits) return 1;
    float z[104]={0},logits[4];
    uint8_t img[64]={0};
    return axs_decode(raw+48,3656,z,logits) || axg_decode(raw+48+3656,*ng,img,logits);
}

/* Read an exact number of decimal tokens, rejecting extra fields and NULs.
   A trailing newline is optional on the last complete record. */
static int row(int count,int head,int upper,uint8_t *ints,float *features) {
    char buf[32];
    int received=0, length=0, total=0;
    for (;;) {
        int c=getchar();
        if (c==EOF && ferror(stdin)) return -1;
        if (c==EOF && !total) return 0;
        if (++total>32768 || c==0) return -1;
        if (c==EOF || isspace((unsigned char)c)) {
            if (length) {
                if (received>=count) return -1;
                buf[length]=0;
                char *end;
                errno=0;
                double v=strtod(buf,&end);
                if (errno || end!=buf+length || !isfinite(v)) return -1;
                if (received<head) {
                    if (v<0 || v>upper) return -1;
                    ints[received]=(uint8_t)v;
                } else {
                    if (!features || fabs(v)>32) return -1;
                    features[received-head]=(float)v;
                }
                ++received;
                length=0;
            }
            if (c==EOF || c=='\n') return received==count?1:-1;
        } else {
            if (length>=31 || !strchr(received<head?"0123456789":"-+.0123456789eE",c)) return -1;
            buf[length++]=(char)c;
        }
    }
}

int main(int argc,char **argv) {
    if (argc<2 || argc>3) {
        fputs("usage: axiom-joint model.axj [full|five|refined]\n",stderr);
        return 2;
    }
    uint8_t raw[4992];
    size_t ng;
    if (checkpoint(argv[1],raw,&ng)) return 2;
    int mode=raw[6];
    if (argc==3) {
        if (!strcmp(argv[2],"full")) mode=0;
        else if (!strcmp(argv[2],"five")) mode=1;
        else if (!strcmp(argv[2],"refined")) mode=2;
        else return 2;
    }
    const uint8_t *layout=raw+20;
    struct Orbits o;
    axiom_partition(&o);
    for (;;) {
        uint8_t x[9], images[256];
        float z[416],logits[4];
        double a[16],b[16],regimes[4],y[8];
        int status=row(425,9,7,x,z);
        if (!status) return 0;
        if (status<0) return 2;
        for (int i=0; i<4; ++i) {
            if (axs_decode(raw+48,3656,z+104*i,logits)) return 2;
            smooth(logits,a+4*i);
        }
        int word,route=0,answer;
        double p,margin;
        if (estimate(a,&word,&p,&margin)) return 2;
        if (mode>0 && margin>GUARD) route=1;
        if (!route && mode==2 && p>.5) {
            margin=refine(&o,a,word,p);
            if (margin>GUARD) route=2;
        }
        if (route) answer=execute(word,layout,x);
        else {
            puts("? 4");
            if (fflush(stdout) || row(256,256,16,images,NULL)!=1) return 2;
            for (int i=0; i<4; ++i) {
                if (axg_decode(raw+48+3656,ng,images+64*i,logits)) return 2;
                smooth(logits,b+4*i);
            }
            if (axiom_orbits(&o,a,b,layout,x,regimes,y)) return 2;
            answer=0;
            for (int j=1; j<8; ++j) if (y[j]>y[answer]) answer=j;
        }
        printf("= %d %d %.17g\n",answer,route,margin);
        if (fflush(stdout)) return 2;
    }
}
