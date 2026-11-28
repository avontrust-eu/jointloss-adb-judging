/* QuantAssess shared contraction kernel for every classical and TT cache.
 * C99; compile with cc -O3 -std=c99 -fPIC -shared contract_kernel.c -o _contract_kernel.so
 * No fast-math: probability and tiny-tail calculations retain IEEE semantics.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

#define SHIFT(R) static void shift##R(double *restrict dst, const double *restrict dp, const double *restrict core, int used, int l, int s) { \
 for(int j=0;j<used;j++) for(int a=0;a<l;a++) { \
  double v=dp[(size_t)j*l+a]; const double *row=core+((size_t)a*10+s)*(R); \
  for(int b=0;b<(R);b++) dst[(size_t)j*(R)+b]+=v*row[b]; \
 }}
SHIFT(1) SHIFT(2) SHIFT(4) SHIFT(6) SHIFT(8) SHIFT(10)

/* C cores: [left, physical=10, right], ordinary row-major doubles.
 * All arithmetic paths are identical for tensor and classical input caches.
 * out: mean dollars, all attach, exceedance, stop loss dollars, all exhaustion,
 *      histogram mass error, negative mass. */
int qa_contract(int n, const double **cores, const int *bonds,
                const int *eq, const int *rain, double fraction,
                double *out, size_t *workspace_bytes) {
    int principal=0, maxrank=1;
    for(int i=0;i<n;i++) {principal+=4*eq[i]+rain[i];if(bonds[i]>maxrank)maxrank=bonds[i];}
    size_t width=(size_t)(principal+1)*maxrank;
    *workspace_bytes=(2*width+4*maxrank)*sizeof(double);
    double *dp=calloc(width,sizeof(double)), *next=calloc(width,sizeof(double));
    double *att=calloc(maxrank,sizeof(double)),*ex=calloc(maxrank,sizeof(double));
    double *an=calloc(maxrank,sizeof(double)),*en=calloc(maxrank,sizeof(double));
    if(!dp||!next||!att||!ex||!an||!en){free(dp);free(next);free(att);free(ex);free(an);free(en);return -1;}
    dp[0]=att[0]=ex[0]=1.; int used=1;
    for(int i=0;i<n;i++) {
        int l=bonds[i], r=bonds[i+1], cap=4*eq[i]+rain[i]; const double *c=cores[i];
        memset(next,0,(size_t)(used+cap)*r*sizeof(double));
        memset(an,0,r*sizeof(double));memset(en,0,r*sizeof(double));
        for(int s=0;s<10;s++) {
            int tick=(s/2)*eq[i]+(s%2)*rain[i];
            double *dst=next+(size_t)tick*r;
            switch(r) {
              case 1:shift1(dst,dp,c,used,l,s);break;
              case 2:shift2(dst,dp,c,used,l,s);break;
              case 4:shift4(dst,dp,c,used,l,s);break;
              case 6:shift6(dst,dp,c,used,l,s);break;
              case 8:shift8(dst,dp,c,used,l,s);break;
              case 10:shift10(dst,dp,c,used,l,s);break;
              default:for(int j=0;j<used;j++)for(int a=0;a<l;a++)for(int b=0;b<r;b++)dst[(size_t)j*r+b]+=dp[(size_t)j*l+a]*c[((size_t)a*10+s)*r+b];
            }
            if(tick>0) for(int a=0;a<l;a++) for(int b=0;b<r;b++) an[b]+=att[a]*c[((size_t)a*10+s)*r+b];
        }
        for(int a=0;a<l;a++)for(int b=0;b<r;b++)en[b]+=ex[a]*c[((size_t)a*10+9)*r+b];
        double *tmp=dp;dp=next;next=tmp;tmp=att;att=an;an=tmp;tmp=ex;ex=en;en=tmp;
        used+=cap;
    }
    double mass=0,neg=0,mean=0,exceed=0,stop=0, threshold=principal*fraction;
    for(int j=0;j<used;j++){double p=dp[j];mass+=p;mean+=j*p;if(p<0)neg-=p;if(j>threshold){exceed+=p;stop+=(j-threshold)*p;}}
    out[0]=mean*2.5e6;out[1]=att[0];out[2]=exceed;out[3]=stop*2.5e6;out[4]=ex[0];out[5]=fabs(mass-1);out[6]=neg;
    free(dp);free(next);free(att);free(ex);free(an);free(en);return 0;
}
