/* AXF1 native stream. Parser and digest host adapted from courier_cli.c.
   Compile with fixed.c, voice.c, glyph.c and BCrypt or OpenSSL libcrypto. */
#include "fixed.h"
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

static int tables(const struct AxfTables *t) {
    printf("%zu %zu\n",sizeof(*t),sizeof(struct AxfScratch));
    for (int i=0;i<AXF_CODES;++i) {
        printf("%u",(unsigned)t->mask[i]);
        for (int j=t->offset[i];j<t->offset[i+1];++j)
            printf(" %u",(unsigned)t->member[j]);
        putchar('\n');
    }
    for (int p=0;p<24;++p) {
        for (int j=0;j<4;++j) printf("%u ",(unsigned)t->perm[p][j]);
        for (int j=0;j<256;++j) printf("%u%c",(unsigned)t->route[p][j],j==255?'\n':' ');
    }
    for (int j=0;j<256;++j)
        printf("%u%c",(unsigned)t->multiplicity[t->histogram[j]],j==255?'\n':' ');
    return 0;
}

int main(int argc,char **argv) {
    if (argc<2 || argc>3) {
        fputs("usage: axiom-faces model.axf [state] or axiom-faces tables\n",stderr);
        return 2;
    }
    struct AxfTables t;
    struct AxfScratch s;
    unsigned state=AXF_RESET;
    uint8_t raw[AXF_BYTES];
    if (axf_init(&t)) return 2;
    if (argc==2 && !strcmp(argv[1],"tables")) return tables(&t);
    if (checkpoint(argv[1],raw) || (argc==3 && decimal(argv[2],AXF_RESET,&state))) return 2;
    for (;;) {
        uint8_t images[256];
        float features[208];
        int64_t out[6];
        unsigned mask;
        int status=record(&mask,features,images);
        if (!status) return 0;
        if (status<0 || axf_step(&t,&s,raw,mask,features,images,state,AXF_GUARDED,out)) return 2;
        for (int i=0;i<6;++i) printf("%" PRId64 "%c",out[i],i==5?'\n':' ');
        if (fflush(stdout)) return 2;
        state=(unsigned)out[1];
    }
}
