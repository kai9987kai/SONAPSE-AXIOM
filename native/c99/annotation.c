/* The two-triple decoder from research/ANNOTATION_RATE.md. The callback
   supplies terminal answers. Every other choice is deterministic and public. */
#include <stddef.h>

typedef int (*ask_fn)(int i,int j,int a,int b,int c,void *user);

static const unsigned char P[4][4]={{0,6,1,7},{4,2,5,7},{2,4,3,7},{5,1,6,7}};
static const unsigned char Q[4][4]={{7,7,0,7},{3,3,4,7},{1,5,2,7},{5,1,6,7}};

/* Returns the number of replies used, or -1 for any invalid argument or reply.
   labels is at least count ints. Discard the entire buffer on failure. */
int axiom_annotate(int count,int budget,ask_fn ask,void *user,int *labels) {
    if (!ask || !labels || count<1 || count>4096 || budget<0 || budget>4096) return -1;
    for (int i=0; i<count; ++i) labels[i]=-1;
    int cursor=0, retained=-1, used=0;
    while ((cursor<count || retained>=0) && used<budget) {
        int i=retained>=0 ? retained : cursor++;
        retained=-1;
        if (cursor==count || used+1==budget) {
            int y=ask(i,i,3,6,7,user);
            ++used;
            for (int d=0; d<4; ++d) if (P[d][d]==y) labels[i]=d;
            if (labels[i]<0) return -1;
            continue;
        }
        int j=cursor++;
        int tail=cursor==count;
        int y=ask(i,j,tail?2:3,6,7,user);
        ++used;
        if (y<0 || y>7) return -1;
        if (!tail && y==7) {
            retained=i;
            labels[j]=3;
            continue;
        }
        int possibilities=0, a=0,b=0;
        for (int u=0; u<4; ++u) for (int v=0; v<4; ++v) if ((tail?Q[u][v]:P[u][v])==y) {
            a=u; b=v; ++possibilities;
        }
        if (!possibilities) return -1;
        if (possibilities==1) {
            labels[i]=a;
            labels[j]=b;
        } else if (tail) {
            int z=ask(j,i,3,6,7,user);
            ++used;
            for (int u=0; u<4; ++u) for (int v=0; v<4; ++v) if (Q[u][v]==y && P[v][u]==z) {
                labels[i]=u; labels[j]=v;
            }
            if (labels[i]<0) return -1;
        } else {
            int k=cursor++, left=y==2 || y==4;
            int z=ask(k,left?i:j,2,6,7,user);
            ++used;
            for (int u=0; u<4; ++u) for (int v=0; v<4; ++v) if (P[u][v]==y)
                for (int w=0; w<4; ++w) if (Q[w][left?u:v]==z) {
                    labels[i]=u; labels[j]=v; labels[k]=w;
                }
            if (labels[k]<0) return -1;
        }
    }
    return used;
}
