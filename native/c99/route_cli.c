/* AXN1 board reader and action stream. See docs/NATIVE_MOTION.md.
 * The controller is exactly the audited source. This translation unit owns
 * file parsing, simulator inputs, station decoding and trace output only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "contact.c"

enum { MAX_LINE=640, POLICIES=8 };
static const char *const labels[POLICIES] = {
    "local", "six", "wait", "first", "streak", "count", "hybrid", "bank"
};
struct Board {
    unsigned n, limit, period;
    uint16_t start, depot, station[4], track[38];
    uint8_t walls[SIZE];
};

/* Read a complete, bounded ASCII row. Preserve EOF vs truncation.
 * Accept LF, CRLF or a final unterminated row. Never skip blank rows. */
static int line(FILE *f, char *buf) {
    unsigned len=0;
    for (;;) {
        int c=fgetc(f);
        if (c==EOF) {
            if (ferror(f)) return -1;
            if (!len) return 0;
            break;
        }
        if (c=='\n') break;
        if (c=='\r' && fgetc(f)=='\n') break;
        if (len>=MAX_LINE-1 || (c!='\t' && (c<32 || c>126))) return -1;
        buf[len++]=(char)c;
    }
    buf[len]='\0';
    return len?1:-1;
}

static const char *spaces(const char *p) {
    while (*p==' ' || *p=='\t') ++p;
    return p;
}

static int number(const char **cursor, unsigned maximum, unsigned *out) {
    const char *p=spaces(*cursor);
    if (*p<'0' || *p>'9') return 0;
    unsigned value=0;
    while (*p>='0' && *p<='9') {
        /* value never exceeds maximum (at most 399) between iterations. */
        value=value*10+(unsigned)(*p++-'0');
        if (value>maximum) return 0;
    }
    if (*p && *p!=' ' && *p!='\t') return 0;
    *cursor=p;
    *out=value;
    return 1;
}

static int decision(const char *p, int assigned, unsigned *word) {
    if (assigned) return number(&p,255,word) && !*spaces(p);
    const unsigned bounds[8]={255,250,255,255,255,4,24,1};
    unsigned d[8];
    for (unsigned i=0; i<8; ++i)
        if (!number(&p,bounds[i],&d[i])) return 0;
    if (*spaces(p) || d[6]%2 || (d[7]!=(unsigned)(d[5]==4)) ||
        (d[4]!=d[2] && d[4]!=d[3]) || (!d[7] && d[0]!=d[4])) return 0;
    *word=d[0];
    return 1;
}

static int board(const char *p, struct Board *b) {
    unsigned n, factor, sites[6], col, top, bottom, phase;
    if (strncmp(p,"AXN1 ",5)) return 0;
    p+=5;
    if (!number(&p,20,&n) || n<5 || !number(&p,50,&factor) || !factor) return 0;
    for (unsigned i=0; i<6; ++i) {
        if (!number(&p,n*n-1,&sites[i])) return 0;
        for (unsigned j=0; j<i; ++j) if (sites[j]==sites[i]) return 0;
    }
    if (!number(&p,n-1,&col) || !number(&p,n-1,&top) ||
        !number(&p,n-1,&bottom) || top>=bottom ||
        !number(&p,2*(bottom-top)-1,&phase)) return 0;
    p=spaces(p);
    if (strlen(p)!=n*n) return 0;
    for (unsigned j=0; j<n*n; ++j) {
        if (p[j]!='0' && p[j]!='1') return 0;
        b->walls[j]=(uint8_t)(p[j]-'0');
    }
    /* Validate the reachable-world assumptions before any action is emitted.
     * This use of the complete map stays outside the local controller. */
    for (unsigned i=0; i<6; ++i)
        if (b->walls[sites[i]] || (i && decide(sites[0],sites[i],n,b->walls,NO_CELL,0)==WAIT)) return 0;
    b->n=n;
    b->limit=n*factor;
    b->start=(uint16_t)sites[0];
    b->depot=(uint16_t)sites[1];
    for (unsigned i=0; i<4; ++i) b->station[i]=(uint16_t)sites[i+2];
    b->period=2*(bottom-top);
    for (unsigned i=0; i<b->period; ++i) {
        unsigned k=(i+phase)%b->period;
        unsigned row=top+(k<=bottom-top?k:b->period-k);
        unsigned cell=row*n+col;
        if (b->walls[cell]) return 0;
        b->track[i]=(uint16_t)cell;
    }
    return 1;
}

static int emit(const struct Board *b, unsigned mode, unsigned word) {
    uint16_t stops[6], result[8];
    uint8_t tape[1000];
    char text[1001];
    stops[0]=b->start;
    stops[5]=b->depot;
    for (unsigned j=0; j<4; ++j) stops[j+1]=b->station[(word>>(6-2*j))&3u];
    if (ax_contact_run(b->n,b->limit,mode,b->walls,stops,b->period,b->track,tape,result) ||
        !result[1] || result[1]>b->limit) return 0;
    for (unsigned j=0; j<result[1]; ++j) {
        if (tape[j]>PICKUP) return 0;
        text[j]="SENW.P"[tape[j]];
    }
    text[result[1]]='\0';
    if (printf("%s %u",labels[mode],word)<0) return 0;
    for (unsigned j=0; j<8; ++j)
        if (printf(" %u",(unsigned)result[j])<0) return 0;
    return printf(" %s\n",text)>0;
}

static int process(FILE *maps, unsigned mode, int assigned) {
    char input[MAX_LINE], layout[MAX_LINE];
    unsigned long rows=0;
    for (;;) {
        int a=line(stdin,input), b=line(maps,layout);
        if (!a && !b && rows) return 0;
        struct Board data;
        unsigned word;
        if (a!=1 || b!=1 || !decision(input,assigned,&word) || !board(layout,&data)) {
            fprintf(stderr,"AXN1: invalid or unpaired record at row %lu\n",rows+1);
            return 2;
        }
        for (unsigned j=0; j<POLICIES; ++j)
            if ((mode==POLICIES || mode==j) && !emit(&data,j,word)) return 2;
        if (fflush(stdout)) return 2;
        ++rows;
    }
}

int main(int argc, char **argv) {
    if ((argc!=3 && argc!=4) || (argc==4 && strcmp(argv[3],"assigned"))) {
        fputs("usage: axiom-route POLICY boards.axn [assigned]\n"
              "POLICY: local six wait first streak count hybrid bank all\n",stderr);
        return 2;
    }
    unsigned mode=0;
    while (mode<POLICIES && strcmp(argv[1],labels[mode])) ++mode;
    if (mode==POLICIES && strcmp(argv[1],"all")) return 2;
#ifdef _WIN32
    if (_setmode(_fileno(stdin),_O_BINARY)==-1) return 2;
#endif
    FILE *maps=fopen(argv[2],"rb");
    if (!maps) { fputs("AXN1: cannot open board file\n",stderr); return 2; }
    int status=process(maps,mode,argc==4);
    if (fclose(maps)) return 2;
    return status;
}
