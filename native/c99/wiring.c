/* Exact rank updates on hard matchings. No external catalogue. */
#include "wiring.h"
#include <string.h>

static int bits(uint32_t x) {
    int n=0;
    while (x) { x&=x-1; ++n; }
    return n;
}

uint32_t axw_event(const struct Wiring *w, uint16_t allowed) {
    uint32_t result=0;
    for (int i=0; i<24; ++i)
        if ((w->edge[i]&allowed)==w->edge[i]) result|=1u<<i;
    return result;
}

/* Insert a new nonempty subset in numerical order if it is not present. */
static int include(uint32_t *values,int n,uint32_t x) {
    int a=0,b=n;
    while (a<b) {
        int mid=(a+b)/2;
        if (x==values[mid]) return n;
        if (x<values[mid]) b=mid; else a=mid+1;
    }
    if (n>=AXW_EVENTS) return -1;
    memmove(values+a+1,values+a,(size_t)(n-a)*sizeof(*values));
    values[a]=x;
    return n+1;
}

int axw_init(struct Wiring *w) {
    memset(w,0,sizeof(*w));
    int n=0;
    for (int k=0; k<256; ++k) {
        unsigned used=0,graph=0;
        for (int i=0; i<4; ++i) {
            int c=(k>>(6-2*i))&3;
            graph|=1u<<(4*i+c);
            used|=1u<<c;
        }
        if (used!=15) continue;
        if (n>=24) return 1;
        w->edge[n]=(uint16_t)graph;
        for (int i=0; i<4; ++i) w->perm[n][i]=(uint8_t)((k>>(6-2*i))&3);
        ++n;
    }
    if (n!=24) return 1;
    n=0;
    for (int i=0; i<4; ++i) for (int j=i+1; j<4; ++j) {
        unsigned rest=0xffffu^(15u<<(4*i))^(15u<<(4*j));
        for (unsigned a=1; a<16; ++a) for (unsigned b=1; b<16; ++b) {
            if ((a&b) && (a!=b || bits(a)<2)) continue;
            uint16_t edges=(uint16_t)(rest|(a<<(4*i))|(b<<(4*j)));
            uint32_t event=axw_event(w,edges);
            if (!event || (n=include(w->events,n,event))<0) return 1;
        }
    }
    return n!=AXW_EVENTS || w->events[n-1]!=AXW_FULL;
}

/* Exact finite compilation, validated on every reachable intersection.
   This function is not a membership test for arbitrary subsets. */
int axw_nodes(const struct Wiring *w,uint32_t set) {
    int k=bits(set);
    switch (k) {
        case 1: return 1;
        case 2: return 3;
        case 3: return 13;
        case 5: return 99;
        case 12: return 28215;
        case 24: return AXW_STATES;
    }
    unsigned u=0;
    for (int i=0; i<24; ++i) if (set&(1u<<i)) u|=w->edge[i];
    int n=bits(u),row=0,col=0;
    for (int i=0; i<4; ++i) {
        if (((u>>(4*i))&15)==15) row=1;
        if (((u>>i)&0x1111)==0x1111) col=1;
    }
    if (k==4) return n==8?17:n==9?69:row && col?62:75;
    if (k==6) return n==10?655:col?951:627;
    if (k==8) return row?5591:1955;
    return 0;
}

int axw_menu(const struct Wiring *w,struct Menu *tmp,uint32_t parent) {
    if (!parent || parent>AXW_FULL) return 1;
    if (tmp->parent==parent) return 0;
    int n=0;
    if (parent==AXW_FULL) {
        n=AXW_EVENTS-1;
        memcpy(tmp->child,w->events,(size_t)n*sizeof(*w->events));
    } else if (bits(parent)==2) {
        uint32_t low=parent&(~parent+1u);
        tmp->child[0]=low; tmp->child[1]=parent^low;
        n=2;
    } else if (bits(parent)>1) {
        for (int i=0; i<AXW_EVENTS; ++i) {
            uint32_t sub=parent&w->events[i];
            if (sub && sub!=parent && (n=include(tmp->child,n,sub))<0) return 1;
        }
    }
    int start=1;
    for (int i=0; i<n; ++i) {
        int size=axw_nodes(w,tmp->child[i]);
        if (size<=0) return 1;
        tmp->offset[i]=(uint32_t)start;
        start+=size;
    }
    if (start!=axw_nodes(w,parent)) return 1;
    tmp->count=n;
    tmp->parent=parent;
    return 0;
}

/* cache=0 uses a single temporary menu. During exhaustive verification a
   separate scratch menu per depth reuses the common prefix of adjacent IDs. */
int axw_unrank(const struct Wiring *w,struct Menu *tmp,int cache,uint32_t code,struct Chain *path) {
    if (code>=AXW_STATES) return 1;
    path->masks[0]=AXW_FULL;
    path->size=1;
    while (code) {
        int d=path->size-1;
        struct Menu *m=tmp+(cache?d:0);
        if (path->size>=AXW_LEVELS || axw_menu(w,m,path->masks[d])) return 1;
        int a=0,b=m->count;
        while (a<b) {
            int i=(a+b)/2;
            if (m->offset[i]>code) b=i; else a=i+1;
        }
        if (!a) return 1;
        code-=m->offset[a-1];
        path->masks[path->size++]=m->child[a-1];
    }
    return 0;
}

int axw_rank(const struct Wiring *w,struct Menu *tmp,int cache,const struct Chain *path,uint32_t *code) {
    if (path->size<1 || path->size>AXW_LEVELS || path->masks[0]!=AXW_FULL) return 1;
    uint32_t result=0;
    for (int d=0; d<path->size-1; ++d) {
        struct Menu *m=tmp+(cache?d:0);
        if (axw_menu(w,m,path->masks[d])) return 1;
        int i=0;
        while (i<m->count && m->child[i]!=path->masks[d+1]) ++i;
        if (i==m->count) return 1;
        result+=m->offset[i];
    }
    if (result>=AXW_STATES) return 1;
    *code=result;
    return 0;
}

int axw_update(const struct Wiring *w,uint32_t event,uint8_t code[3],uint32_t *best) {
    uint32_t id=code[0]+(code[1]<<8)+(code[2]<<16);
    struct Menu tmp={0};
    struct Chain old,next;
    if (!event || axw_unrank(w,&tmp,0,id,&old)) return 1;
    next.size=1;
    next.masks[0]=AXW_FULL;
    for (int i=0; i<old.size; ++i) {
        uint32_t x=event&old.masks[i];
        if (!x) break;
        if (x==next.masks[next.size-1]) continue;
        if (next.size>=AXW_LEVELS) return 1;
        next.masks[next.size++]=x;
    }
    if (axw_rank(w,&tmp,0,&next,&id)) return 1;
    *best=next.masks[next.size-1];
    for (int i=0; i<3; ++i) code[i]=(uint8_t)(id>>(8*i));
    return 0;
}

uint32_t axw_ordinal(const struct Wiring *w,uint16_t allowed,uint8_t state[8]) {
    uint8_t r[16];
    unsigned used=0;
    for (int i=0; i<16; ++i) {
        unsigned score=(state[i/2]>>(4*(i%2)))&15;
        r[i]=(uint8_t)((allowed&(1u<<i))?score+1:0);
        used|=1u<<r[i];
    }
    memset(state,0,8);
    for (int i=0; i<16; ++i) {
        r[i]=(uint8_t)bits(used&((1u<<r[i])-1));
        state[i/2]|=(uint8_t)(r[i]<<(4*(i%2)));
    }
    int high=-1;
    uint32_t best=0;
    for (int p=0; p<24; ++p) {
        int lowest=16;
        for (int i=0; i<4; ++i) {
            int rank=r[4*i+w->perm[p][i]];
            if (lowest>rank) lowest=rank;
        }
        if (lowest>high) { high=lowest; best=0; }
        if (lowest==high) best|=1u<<p;
    }
    return best;
}
