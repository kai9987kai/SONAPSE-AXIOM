/* EXG1 command. File and packet parsing reuse the published AXF1/EX1 logic.
   Build with exg.c, exchange.c, fixed.c, glyph.c, voice.c and BCrypt or libcrypto. */
#include "exg.h"
#include <inttypes.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

enum { MODEL=AXF_BYTES, FIELDS=465 };

struct Digest {
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg;
    BCRYPT_HASH_HANDLE hash;
#else
    EVP_MD_CTX *ctx;
#endif
};

static int begin(struct Digest *d) {
#ifdef _WIN32
    return BCryptOpenAlgorithmProvider(&d->alg,BCRYPT_SHA256_ALGORITHM,NULL,0)!=0 ||
        BCryptCreateHash(d->alg,&d->hash,NULL,0,NULL,0,0)!=0;
#else
    d->ctx=EVP_MD_CTX_new();
    return !d->ctx || EVP_DigestInit_ex(d->ctx,EVP_sha256(),NULL)!=1;
#endif
}

static int feed(struct Digest *d,uint8_t *data,size_t n) {
#ifdef _WIN32
    return BCryptHashData(d->hash,data,(ULONG)n,0)!=0;
#else
    return EVP_DigestUpdate(d->ctx,data,n)!=1;
#endif
}

static int end(struct Digest *d,uint8_t *sum) {
#ifdef _WIN32
    int error=!d->hash || BCryptFinishHash(d->hash,sum,32,0)!=0;
    if (d->hash) BCryptDestroyHash(d->hash);
    if (d->alg) BCryptCloseAlgorithmProvider(d->alg,0);
    return error;
#else
    unsigned int n=0;
    int error=!d->ctx || EVP_DigestFinal_ex(d->ctx,sum,&n)!=1 || n!=32;
    EVP_MD_CTX_free(d->ctx);
    return error;
#endif
}

static int checkpoint(const char *path,uint8_t *raw) {
    FILE *f=fopen(path,"rb");
    if (!f) return 1;
    int ok=fread(raw,1,MODEL,f)==MODEL && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if (!ok || axf_contract(raw,MODEL)) return 1;
    struct Digest d={0};
    uint8_t sum[32];
    int err=begin(&d) || feed(&d,raw,MODEL-32);
    return end(&d,sum) || err || memcmp(sum,raw+MODEL-32,32);
}

static int decimal(const char *s,unsigned max,unsigned *out) {
    if (!*s || strlen(s)>8 || strspn(s,"0123456789")!=strlen(s)) return 1;
    unsigned long value=strtoul(s,NULL,10);
    if (value>max) return 1;
    *out=(unsigned)value;
    return 0;
}

/* A single newline terminates each nonempty record. Reject NULs and extra fields. */
static int record(unsigned *field,float *features,uint8_t *images) {
    int count=0,length=0,total=0;
    char buf[32];
    for (;;) {
        int c=getchar();
        if (c==EOF && ferror(stdin)) return -1;
        if (c==EOF && !total) return 0;
        if (++total>32768 || c==0) return -1;
        if (c==EOF || isspace((unsigned char)c)) {
            if (length) {
                buf[length]=0;
                if (!count) {
                    if (decimal(buf,15,field)) return -1;
                } else if (count>=FIELDS) return -1;
                else if (count<=208) {
                    if (strspn(buf,"-+.0123456789eE")!=(size_t)length) return -1;
                    char *last;
                    errno=0;
                    double x=strtod(buf,&last);
                    if (errno || last!=buf+length || !isfinite(x) || fabs(x)>32.) return -1;
                    features[count-1]=(float)x;
                } else {
                    unsigned value;
                    if (decimal(buf,16,&value)) return -1;
                    images[count-209]=(uint8_t)value;
                }
                ++count;
                length=0;
            }
            if (c==EOF || c=='\n') return count==FIELDS?1:-1;
        } else {
            if (length>=31) return -1;
            buf[length++]=(char)c;
        }
    }
}

static int sidecar(const char *path,uint8_t *rule,uint8_t *model,uint32_t *ratio) {
    FILE *f=fopen(path,"rb");
    if (!f) return 1;
    int ok=fread(rule,1,EXG_SIZE,f)==EXG_SIZE && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    if (!ok || exg_valid(rule,EXG_SIZE,ratio)) return 1;
    struct Digest d={0};
    uint8_t sum[32];
    int err=begin(&d) || feed(&d,rule,8) || feed(&d,model,MODEL);
    return end(&d,sum) || err || memcmp(sum,rule+8,12);
}

int main(int argc,char **argv) {
    if (argc<3 || argc>5) {
        fputs("usage: axiom-gate model.axf rank.exg [state] [reset-period]\n",stderr);
        return 2;
    }
    struct Ex1Tables t;
    struct AxfScratch scratch;
    uint8_t model[MODEL],rule[EXG_SIZE];
    uint32_t ratio[2];
    if (checkpoint(argv[1],model) || sidecar(argv[2],rule,model,ratio) || ex1_init(&t)) return 2;
    if (argc==4 && !strcmp(argv[3],"audit")) {
        printf("EXG1 %02x%02x%02x%02x %" PRIu32 " %" PRIu32 " %zu %zu\n",
               (unsigned)rule[4],(unsigned)rule[5],(unsigned)rule[6],(unsigned)rule[7],
               ratio[0],ratio[1],sizeof(t),sizeof(scratch));
        return 0;
    }
    unsigned state=EX1_RESET,period=0,turn=0;
    if ((argc>=4 && decimal(argv[3],EX1_CODES-1,&state)) ||
        (argc==5 && (decimal(argv[4],65536,&period) || !period))) return 2;
    for (;;) {
        uint8_t images[256],out[EX1_FIELDS];
        float features[208];
        unsigned mask=0;
        int status=record(&mask,features,images);
        if (!status) return 0;
        if (status<0 || exg_step(&t,&scratch,model,rule,mask,features,images,state,out)) return 2;
        for (int i=0;i<EX1_FIELDS;++i) printf("%u%c",(unsigned)out[i],i==EX1_FIELDS-1?'\n':' ');
        if (fflush(stdout)) return 2;
        state=out[1];
        if (period && ++turn==period) {
            state=EX1_RESET;
            turn=0;
        }
    }
}
