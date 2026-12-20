/* AXW1 streaming driver. See docs/COURIER.md for the wire protocol.
   Link with wiring.c, voice.c, glyph.c and BCrypt or OpenSSL libcrypto. */
#include "wiring.h"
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

int axs_decode(const uint8_t *,size_t,const float *,float *);
int axg_decode(const uint8_t *,size_t,const uint8_t *,float *);

enum { MODEL = 4976, HEAD = 32, SPEECH = 3656, GLYPH = 1256, FIELDS = 465 };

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
    if (!ok || (raw[6]!=0 && raw[6]!=6)) return 1;
    uint8_t header[HEAD]={'A','X','W','1',1,1,0,4,72,14,232,4,
         0,1,2,3,0,1,2,3,8,13,8,8,8,16,8,2,1,100,10,20};
    header[6]=raw[6];
    for (int i=0; i<4; ++i) header[12+i]=(uint8_t)(raw[6]+i);
    if (memcmp(header,raw,HEAD) || raw[HEAD+5]!=raw[6] || raw[HEAD+SPEECH+6]!=8) return 1;
    struct Digest d={0};
    uint8_t sum[32],img[64]={0};
    float features[104]={0},out[4];
    int err=begin(&d) || feed(&d,raw,MODEL-32);
    if (end(&d,sum) || err || memcmp(sum,raw+MODEL-32,32)) return 1;
    return axs_decode(raw+HEAD,SPEECH,features,out) || axg_decode(raw+HEAD+SPEECH,GLYPH,img,out);
}

static void store3(uint8_t *dst,uint32_t id) {
    for (int j=0; j<3; ++j) dst[j]=(uint8_t)(id>>(8*j));
}

/* Diagnostic only. Cache one child list per depth for consecutive identifiers.
   Hash the same canonical records as the Python certificate, in 8 KiB chunks. */
static int identifiers(const struct Wiring *w) {
    struct Digest d={0};
    struct Menu cache[AXW_LEVELS]={0};
    uint8_t buf[8192],sum[32];
    int error=begin(&d);
    size_t pos=0;
    for (uint32_t i=0; !error && i<AXW_STATES; ++i) {
        struct Chain p;
        uint32_t id;
        if (axw_unrank(w,cache,1,i,&p) || axw_rank(w,cache,1,&p,&id) || id!=i) {
            error=1;
            break;
        }
        store3(buf+pos,i);
        pos+=3;
        buf[pos++]=(uint8_t)p.size;
        for (int j=p.size-1; j>=0; --j,pos+=3) store3(buf+pos,p.masks[j]);
        if (pos+4+3*AXW_LEVELS>sizeof(buf)) {
            error=feed(&d,buf,pos);
            pos=0;
        }
    }
    if (pos && !error) error=feed(&d,buf,pos);
    if (end(&d,sum) || error) return 2;
    printf("%d ",AXW_STATES);
    for (int j=0; j<32; ++j) printf("%02x",(unsigned)sum[j]);
    printf(" %zu %zu %zu\n",sizeof(*w),sizeof(*cache),sizeof(struct Chain));
    return 0;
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
                    if (decimal(buf,features?15:AXW_FULL,field)) return -1;
                } else if (!features || count>=FIELDS) return -1;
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
            if (c==EOF || c=='\n') return count==(features?FIELDS:1)?1:-1;
        } else {
            if (length>=31) return -1;
            buf[length++]=(char)c;
        }
    }
}

static int catalogue(const struct Wiring *w) {
    struct Menu tmp={0};
    for (;;) {
        unsigned parent;
        int status=record(&parent,NULL,NULL);
        if (!status) return 0;
        if (status<0 || axw_menu(w,&tmp,parent)) return 2;
        printf("%u %d %d",parent,axw_nodes(w,parent),tmp.count);
        for (int i=0; i<tmp.count; ++i) printf(" %u",(unsigned)tmp.child[i]);
        putchar('\n');
    }
}

static int smooth(const float *logits,double *p) {
    int label=0;
    double total=0;
    for (int i=1; i<4; ++i) if (logits[i]>logits[label]) label=i;
    for (int i=0; i<4; ++i) {
        p[i]=exp((double)logits[i]-logits[label]);
        total+=p[i];
    }
    for (int i=0; i<4; ++i) p[i]=.99*(p[i]/total)+.0025;
    int top=0;
    for (int i=1; i<4; ++i) if (p[i]>p[top]) top=i;
    return top;
}

static int choose(const struct Wiring *w,uint32_t best,const double *a,const double *b) {
    double scores[256],total=0;
    for (int i=0; i<256; ++i) {
        int x[4];
        double am=1,bm=0;
        for (int j=0; j<4; ++j) {
            x[j]=(i>>(6-2*j))&3;
            am*=a[4*j+x[j]];
        }
        for (int p=0; p<24; ++p) if (best&(1u<<p)) {
            double v=1;
            for (int j=0; j<4; ++j) v*=b[4*w->perm[p][j]+x[j]];
            bm+=v;
        }
        scores[i]=am*bm;
        total+=scores[i];
    }
    int word=0;
    double high=-1;
    for (int i=0; i<256; ++i) {
        double s=nearbyint((scores[i]/total)*1e10);
        if (s>high) { high=s; word=i; }
    }
    return word;
}

int main(int argc,char **argv) {
    if (argc<2 || argc>3) {
        fputs("usage: axiom-courier model.axw [code|edges] or axiom-courier identifiers|catalogue\n",stderr);
        return 2;
    }
    struct Wiring w;
    if (axw_init(&w)) return 2;
    if (argc==2 && !strcmp(argv[1],"identifiers")) return identifiers(&w);
    if (argc==2 && !strcmp(argv[1],"catalogue")) return catalogue(&w);
    uint8_t raw[MODEL],state[8]={0};
    if (checkpoint(argv[1],raw)) return 2;
    int edges=argc==3 && !strcmp(argv[2],"edges");
    if (argc==3 && !edges) {
        unsigned id;
        if (decimal(argv[2],AXW_STATES-1,&id)) return 2;
        store3(state,id);
    }
    for (;;) {
        uint8_t images[256];
        float features[208],logits[4];
        unsigned revealed;
        int status=record(&revealed,features,images);
        if (!status) return 0;
        if (status<0 || !(revealed==3 || revealed==5 || revealed==6 ||
                          revealed==9 || revealed==10 || revealed==12)) return 2;
        int v[4],g[4],used=0;
        double a[16],b[16];
        for (int i=0; i<4; ++i) {
            if (revealed&(1u<<i)) {
                if (axs_decode(raw+HEAD,SPEECH,features+104*used++,logits)) return 2;
                v[i]=smooth(logits,a+4*i);
            } else {
                for (int j=0; j<4; ++j) a[4*i+j]=.25;
                v[i]=-1;
            }
            if (axg_decode(raw+HEAD+SPEECH,GLYPH,images+64*i,logits)) return 2;
            g[i]=smooth(logits,b+4*i);
        }
        uint16_t allowed=0;
        for (int i=0; i<4; ++i) for (int j=0; j<4; ++j)
            if (v[i]<0 || v[i]==g[j]) allowed|=(uint16_t)(1u<<(4*i+j));
        uint32_t event=axw_event(&w,allowed),best;
        int inconsistent=!event;
        if (!event) event=AXW_FULL;
        if (edges) best=axw_ordinal(&w,inconsistent?0xffff:allowed,state);
        else if (axw_update(&w,event,state,&best)) return 2;
        printf("%d ",choose(&w,best,a,b));
        if (edges) {
            for (int i=0; i<8; ++i) printf("%02x",(unsigned)state[i]);
        } else printf("%u",state[0]+((unsigned)state[1]<<8)+((unsigned)state[2]<<16));
        printf(" %u %u %d",(unsigned)best,(unsigned)event,inconsistent);
        for (int i=0; i<4; ++i) printf(" %d",v[i]);
        for (int i=0; i<4; ++i) printf(" %d",g[i]);
        putchar('\n');
        if (fflush(stdout)) return 2;
    }
}
