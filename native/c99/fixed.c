/* AXF1 integer itinerary search. See research/FIXED_FACES_PROTOCOL.md. */
#include "fixed.h"
#include <math.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

int axs_decode(const uint8_t *,size_t,const float *,float *);
int axg_decode(const uint8_t *,size_t,const uint8_t *,float *);

static unsigned bits(uint32_t v) {
    unsigned n=0;
    while (v) { ++n; v&=v-1; }
    return n;
}

static int add(struct AxfTables *t,int *count,uint32_t mask) {
    if (!mask || *count>=AXF_CODES) return 1;
    int at=*count;
    unsigned k=bits(mask);
    while (at>0) {
        uint32_t prev=t->mask[at-1];
        if (prev==mask) return 1;
        if (bits(prev)<k || (bits(prev)==k && prev<mask)) break;
        t->mask[at--]=prev;
    }
    t->mask[at]=mask;
    ++*count;
    return 0;
}

static int digit(int word,int position) {
    return (word>>(6-2*position))&3;
}

int axf_init(struct AxfTables *t) {
    if (!t) return 1;
    int size=0,count=0;
    uint32_t edge[4][4]={{0}};
    memset(t,0,sizeof(*t));
    for (int x=0;x<256;++x) {
        unsigned seen=0;
        for (int i=0;i<4;++i) seen|=1u<<digit(x,i);
        if (seen!=15) continue;
        if (size>=24 || add(t,&count,1u<<size)) return 1;
        for (int i=0;i<4;++i) {
            int j=digit(x,i);
            t->perm[size][i]=(uint8_t)j;
            edge[i][j]|=1u<<size;
        }
        ++size;
    }
    if (size!=24) return 1;
    for (int p=0;p<24;++p) for (int q=0;q<p;++q) {
        int different=0;
        for (int i=0;i<4;++i) different+=t->perm[p][i]!=t->perm[q][i];
        if ((different==2 || different==3) && add(t,&count,(1u<<p)|(1u<<q))) return 1;
    }
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
        if (add(t,&count,edge[i][j])) return 1;
        for (int k=j+1;k<4;++k) {
            if (add(t,&count,edge[i][j]|edge[i][k])) return 1;
            if (i && add(t,&count,(edge[0][j]&edge[i][k])|(edge[0][k]&edge[i][j]))) return 1;
        }
    }
    if (add(t,&count,0xffffff) || count!=AXF_CODES) return 1;
    unsigned n=0;
    for (int id=0;id<AXF_CODES;++id) {
        t->offset[id]=(uint16_t)n;
        for (int p=0;p<24;++p) if (t->mask[id]&(1u<<p)) {
            if (n>=AXF_MEMBERS) return 1;
            t->member[n++]=(uint8_t)p;
        }
        unsigned k=n-t->offset[id];
        if (k==0 || 24%k || (k!=24 && 276%k)) return 1;
    }
    if (n!=AXF_MEMBERS) return 1;
    t->offset[AXF_CODES]=(uint16_t)n;
    int bucket[125]={0},groups=0;
    for (int x=0;x<256;++x) {
        int histogram[4]={0},factor=1;
        for (int i=0;i<4;++i) factor*=++histogram[digit(x,i)];
        /* Three counts suffice since each word has length four. */
        int key=25*histogram[0]+5*histogram[1]+histogram[2];
        if (!bucket[key]) {
            if (groups>=35) return 1;
            t->multiplicity[groups]=(uint8_t)factor;
            bucket[key]=++groups;
        }
        t->histogram[x]=(uint8_t)(bucket[key]-1);
        for (int p=0;p<24;++p) {
            int word=0;
            for (int i=0;i<4;++i) word|=digit(x,i)<<(6-2*t->perm[p][i]);
            t->route[p][x]=(uint8_t)word;
        }
    }
    return groups!=35;
}

int axf_contract(const uint8_t *raw,size_t size) {
    if (!raw || size!=AXF_BYTES || (raw[6]!=0 && raw[6]!=6)) return 1;
    uint8_t header[32]={'A','X','F','1',1,1,0,4,72,14,232,4,
        0,1,2,3,0,1,2,3,8,8,2,1,100,2,25,9,30,16,32,251};
    header[6]=raw[6];
    for (int i=0;i<4;++i) header[12+i]=(uint8_t)(raw[6]+i);
    if (memcmp(header,raw,32) || raw[37]!=raw[6] || raw[3694]!=8) return 1;
    uint8_t image[64]={0};
    float features[104]={0},out[4];
    return axs_decode(raw+32,3656,features,out) || axg_decode(raw+3688,1256,image,out);
}

/* Clip the gap once. Every later rounding operation is integer. */
static int map_logits(const float *logits,uint16_t *counts) {
    int64_t r[4],remainder[4],total=0;
    int top=0,need=512;
    for (int i=0;i<4;++i) {
        if (!isfinite(logits[i]) || fabs(logits[i])>1e20) return 1;
        if (logits[i]>logits[top]) top=i;
    }
    for (int i=0;i<4;++i) {
        double gap=(double)logits[top]-logits[i];
        r[i]=(1<<30)-(int64_t)((gap>32 ? 32 : gap)*(1<<14)+.5);
        for (int j=0;j<16;++j) r[i]=(r[i]*r[i]+(1<<29))>>30;
        total+=r[i];
    }
    for (int i=0;i<4;++i) {
        int64_t num=512*(396*r[i]+total);
        counts[i]=(uint16_t)(num/(400*total));
        remainder[i]=num%(400*total);
        need-=counts[i];
    }
    for (int j=0;j<need;++j) {
        int high=0;
        for (int i=1;i<4;++i) if (remainder[i]>remainder[high]) high=i;
        ++counts[high];
        remainder[high]=-1;
    }
    return 0;
}

static int project(const struct AxfTables *t,struct AxfScratch *s,unsigned state) {
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
        int64_t product=0;
        int missing=1;
        for (int c=0;c<4;++c) {
            product+=(int64_t)s->a[4*i+c]*s->b[4*j+c];
            if (s->a[4*i+c]!=1) missing=0;
        }
        s->inner[i][j]=missing ? 1 : product;
    }
    int64_t total=0;
    int k=t->offset[state+1]-t->offset[state];
    for (int p=0;p<24;++p) {
        s->weight[p]=(uint16_t)(1+(k!=24 && (t->mask[state]&(1u<<p)) ? 276/k : 0));
        int64_t value=s->weight[p];
        for (int i=0;i<4;++i) value*=s->inner[i][t->perm[p][i]];
        s->posterior[p]=value;
        total+=value;
    }
    int64_t high=INT64_MIN;
    int id=0;
    for (int i=0;i<AXF_CODES;++i) {
        int left=t->offset[i],right=t->offset[i+1];
        int64_t sum=0;
        for (int j=left;j<right;++j) sum+=s->posterior[t->member[j]];
        int64_t gain=(2*sum-total)*(24/(right-left));
        if (gain>high) { id=i; high=gain; }
    }
    return id;
}

static int64_t mass(const uint16_t *a,int x) {
    return (int64_t)a[x>>6]*a[4+((x>>4)&3)]*a[8+((x>>2)&3)]*a[12+(x&3)];
}

/* Return whether one word beats the sum of the best competing terms. */
static int certify(const struct AxfTables *t,struct AxfScratch *s,int64_t *out) {
    int64_t *high=s->work.proof.high,*rival=s->work.proof.competitor;
    uint8_t *leader=s->work.proof.leader;
    int champion=0;
    for (int p=0;p<24;++p) {
        int best[4],second[4],word=0;
        int64_t product=s->weight[p];
        for (int i=0;i<4;++i) {
            const uint16_t *a=s->a+4*i,*b=s->b+4*t->perm[p][i];
            int winner=0,u=0,v=0;
            for (int c=0;c<4;++c) {
                int value=(int)a[c]*b[c];
                if (value>u) { v=u; u=value; winner=c; }
                else if (value>v) v=value;
            }
            best[i]=u;
            second[i]=v;
            word=4*word+winner;
            product*=u;
        }
        leader[p]=(uint8_t)word;
        high[p]=product;
        int64_t other=0;
        for (int i=0;i<4;++i) {
            int64_t change=product/best[i]*second[i];
            if (change>other) other=change;
        }
        rival[p]=other;
        if (product>high[champion]) champion=p;
    }
    int x=leader[champion];
    int64_t upper=0,sum=0;
    for (int p=0;p<24;++p) {
        upper+=leader[p]==x ? rival[p] : high[p];
        sum+=s->weight[p]*mass(s->b,t->route[p][x]);
    }
    out[3]=x;
    out[4]=sum*mass(s->a,x);
    out[5]=upper;
    out[2]=out[4]>upper;
    return (int)out[2];
}

static int search(const struct AxfTables *t,struct AxfScratch *s,unsigned state,int mode) {
    int64_t *v=s->work.table.visual,*sums=s->work.table.sums;
    for (int i=0;i<256;++i) v[i]=mass(s->b,i);
    if (mode!=AXF_DIRECT) {
        memset(sums,0,sizeof(s->work.table.sums));
        for (int i=0;i<256;++i) sums[t->histogram[i]]+=v[i];
        for (int i=0;i<35;++i) sums[i]*=t->multiplicity[i];
    }
    int begin=t->offset[state],end=t->offset[state+1];
    int factor=end-begin==24 ? 0 : 276/(end-begin);
    int64_t high=-1;
    int word=0;
    for (int x=0;x<256;++x) {
        int64_t sum=0;
        if (mode==AXF_DIRECT) {
            for (int p=0;p<24;++p) sum+=s->weight[p]*v[t->route[p][x]];
        } else {
            if (factor) for (int j=begin;j<end;++j) sum+=v[t->route[t->member[j]][x]];
            sum=sums[t->histogram[x]]+factor*sum;
        }
        int64_t score=sum*mass(s->a,x);
        if (score>high) { high=score; word=x; }
    }
    return word;
}

static void decide(const struct AxfTables *t,struct AxfScratch *s,unsigned state,int mode,int64_t *out) {
    memset(out,0,6*sizeof(*out));
    out[1]=project(t,s,state);
    /* Projection leaves the predictive weights intact. */
    if (mode==AXF_GUARDED && certify(t,s,out)) out[0]=out[3];
    else out[0]=search(t,s,state,mode);
}

int axf_step(const struct AxfTables *t,struct AxfScratch *s,const uint8_t *raw,
             unsigned mask,const float *features,const uint8_t *images,
             unsigned state,int mode,int64_t *out) {
    if (!t || !s || !raw || !features || !images || !out || mask>15 || bits(mask)!=2 ||
        state>=AXF_CODES || mode<0 || mode>AXF_GUARDED) return 1;
    float logits[4];
    int seen=0;
    for (int i=0;i<4;++i) {
        if (mask&(1u<<i)) {
            if (axs_decode(raw+32,3656,features+104*seen++,logits) || map_logits(logits,s->a+4*i)) return 1;
        } else {
            for (int c=0;c<4;++c) s->a[4*i+c]=1;
        }
        if (axg_decode(raw+3688,1256,images+64*i,logits) || map_logits(logits,s->b+4*i)) return 1;
    }
    decide(t,s,state,mode,out);
    return 0;
}

/* Batch API for verification. Raw buffer was checked by the Python host.
   Rows are packed masks[count], float[count][208], uint8[count][256],
   int64[count][6]. The sequence starts at reset every 'length' rows. */
API int axf_batch(const uint8_t *raw,size_t size,const uint8_t *masks,const float *features,
                  const uint8_t *images,int count,int length,int mode,int64_t *out) {
    struct AxfTables t;
    struct AxfScratch s;
    if (!masks || !features || !images || !out || count<1 || count>65536 ||
        length<1 || length>count || count%length || axf_contract(raw,size) || axf_init(&t)) return 1;
    unsigned state=AXF_RESET;
    for (int i=0;i<count;++i) {
        if (!(i%length)) state=AXF_RESET;
        if (axf_step(&t,&s,raw,masks[i],features+208*i,images+256*i,state,mode,out+6*i)) return 1;
        state=(unsigned)out[6*i+1];
    }
    return 0;
}

/* Diagnostic input has a and b concatenated as uint16[count][32]. The
   independently supplied initial identifiers do not carry across rows. */
API int axf_integers(const uint16_t *counts,const uint8_t *states,int count,int mode,int64_t *out) {
    struct AxfTables t;
    struct AxfScratch s;
    if (!counts || !states || !out || count<1 || count>65536 || mode<0 ||
        mode>AXF_GUARDED || axf_init(&t)) return 1;
    for (int i=0;i<count;++i,counts+=32) {
        if (states[i]>=AXF_CODES) return 1;
        int erased=0;
        for (int row=0;row<8;++row) {
            int sum=0;
            for (int j=0;j<4;++j) {
                unsigned v=counts[4*row+j];
                if (!v || v>=512) return 1;
                sum+=(int)v;
            }
            if (row<4 && sum==4) ++erased;
            else if (sum!=512) return 1;
        }
        if (erased!=2) return 1;
        memcpy(s.a,counts,sizeof(s.a));
        memcpy(s.b,counts+16,sizeof(s.b));
        decide(&t,&s,states[i],mode,out+6*i);
    }
    return 0;
}

API int axf_probabilities(const float *logits,int count,uint16_t *out) {
    if (!logits || !out || count<1 || count>65536) return 1;
    for (int i=0;i<count;++i) if (map_logits(logits+4*i,out+4*i)) return 1;
    return 0;
}
