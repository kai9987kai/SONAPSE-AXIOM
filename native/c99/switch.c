/* Factorised forward filter. Public buffers are row-major double arrays.
   This kernel has no model loader or global state. Caller supplies buffers
   sized as indicated, with no overlap. Input posterior is updated in place. */
#include <math.h>
#include <stddef.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int axiom_switch(int n, int h, int k, double share, const double *rate, /* h */
                        const double *e, /* n*k */ double *p, /* h*k */
                        double *context, /* n*k */ double *mode, /* n*h */
                        double *logz /* n */) {
    if (!rate || !e || !p || !context || !mode || !logz || h<1 || h>8 || k<1 || k>8 ||
        n<1 || n>4096 || !(share>=0 && share<=1)) return 1;
    double total=0, col[8], row[8], q[64];
    for (int a=0; a<h; ++a) {
        if (!(rate[a]>=1e-8 && rate[a]<=1)) return 2;
        for (int c=0; c<k; ++c) {
            if (!(p[a*k+c]>=0 && p[a*k+c]<=1+1e-8)) return 2;
            total+=p[a*k+c];
        }
    }
    if (fabs(total-1)>1e-8) return 2;
    for (int i=0; i<n; ++i) {
        total=0;
        for (int c=0; c<k; ++c) {
            double x=e[i*k+c];
            if (!(x>0 && x<=1+1e-8)) return 3;
            total+=x;
        }
        if (fabs(total-1)>1e-8) return 3;
    }
    for (int i=0; i<n; ++i) {
        for (int c=0; c<k; ++c) {
            col[c]=0;
            for (int a=0; a<h; ++a) col[c]+=p[a*k+c];
        }
        for (int a=0; a<h; ++a) {
            row[a]=0;
            for (int c=0; c<k; ++c) {
                q[a*k+c]=(1-share)*p[a*k+c]+(share/h)*col[c];
                row[a]+=q[a*k+c];
            }
        }
        total=0;
        for (int a=0; a<h; ++a) {
            for (int c=0; c<k; ++c) {
                p[a*k+c]=((1-rate[a])*q[a*k+c]+rate[a]/k*row[a])*e[i*k+c];
                total+=p[a*k+c];
            }
        }
        if (!(total>0)) return 4;
        logz[i]=log(total);
        for (int c=0; c<k; ++c) context[i*k+c]=0;
        for (int a=0; a<h; ++a) {
            mode[i*h+a]=0;
            for (int c=0; c<k; ++c) {
                p[a*k+c]/=total;
                context[i*k+c]+=p[a*k+c];
                mode[i*h+a]+=p[a*k+c];
            }
        }
    }
    return 0;
}
