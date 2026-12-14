/* Compensated two-double re-evaluation for a fixed serialized L (not exact interval arithmetic). */
#include <math.h>
#include <stdlib.h>
typedef struct { double hi,lo; } pair;
static inline pair from(double x){return (pair){x,0};}
static inline pair plus(pair a,pair b){
    double t=a.hi+b.hi, d=t-a.hi;
    double rest=(a.hi-(t-d))+(b.hi-d)+(a.lo+b.lo);
    double x=t+rest;
    return (pair){x, (t-x)+rest};
}
static inline pair neg(pair a){return (pair){-a.hi,-a.lo};}
static inline pair mul(pair a,pair b){
    double t=a.hi*b.hi;
    double rest=fma(a.hi,b.hi,-t)+(a.lo*b.hi+a.hi*b.lo);
    double x=t+rest;
    return (pair){x,(t-x)+rest};
}
static inline pair div2d(pair a,pair b){
    pair t=from(a.hi/b.hi);
    pair rem=plus(a,neg(mul(t,b)));
    return plus(t,from(rem.hi/b.hi));
}
static const pair ln2={0.6931471805599453,2.31904681384629961549e-17};
static pair factorial[23];
static void init(void){
    factorial[0]=from(1.);
    for(int k=1;k<=22;k++)factorial[k]=div2d(factorial[k-1],from(k));
}
static pair exponential(pair t){
    if(t.hi< -700.)return from(0.);
    int n=(int)nearbyint(t.hi/ln2.hi);
    pair x=plus(t,neg(mul(ln2,from(n))));
    pair y=factorial[22];
    for(int k=21;k>=0;k--)y=plus(mul(y,x),factorial[k]);
    return (pair){ldexp(y.hi,n),ldexp(y.lo,n)};
}
static pair logarithm(pair x){
    pair y=from(log(x.hi));
    pair expy=exponential(y);
    pair delta=div2d(plus(x,neg(expy)),expy);
    return plus(y,plus(delta,mul(from(-.5),mul(delta,delta))));
}
void probe(double x,double *a){
    init();pair e=exponential(from(x));pair y=logarithm(e);
    a[0]=e.hi;a[1]=e.lo;a[2]=y.hi;a[3]=y.lo;
}
void evaluate(int N,int K,double *L,double slope,double *q,double *loga,double *result,double *max_lhs){
    init();
    pair *lhs=calloc(K,sizeof(pair)),*p=calloc(K,sizeof(pair)),*marginal=calloc(K,sizeof(pair));
    pair risk=from(0.),information=from(0.),dual=from(0.);
    pair s=from(slope),n=from(N);
    for(int r=0;r<N;r++){
        pair z=from(0.),el=from(0.),a=from(loga[r]);
        double b=L[r*K];
        for(int j=1;j<K;j++)b=fmin(b,L[r*K+j]);
        pair factor=exponential(mul(ln2,plus(a,neg(mul(s,from(b))))));
        dual=plus(dual,a);
        for(int j=0;j<K;j++){
            pair l=from(L[r*K+j]);
            pair kernel=exponential(mul(neg(ln2),mul(s,plus(l,from(-b)))));
            p[j]=mul(from(q[j]),kernel);
            lhs[j]=plus(lhs[j],mul(factor,kernel));
            z=plus(z,p[j]);
            el=plus(el,mul(p[j],l));
        }
        pair inv=div2d(from(1.),z);
        for(int j=0;j<K;j++)marginal[j]=plus(marginal[j],mul(p[j],inv));
        el=mul(el,inv);
        risk=plus(risk,el);
        information=plus(information,plus(mul(s,plus(from(b),neg(el))),neg(div2d(logarithm(z),ln2))));
    }
    information=div2d(information,n);
    for(int j=0;j<K;j++){
        pair m=div2d(marginal[j],n);
        if(m.hi>0.)information=plus(information,neg(mul(m,div2d(logarithm(div2d(m,from(q[j]))),ln2))));
        max_lhs[j]=div2d(lhs[j],n).hi;
    }
    result[0]=div2d(risk,n).hi;result[1]=information.hi;result[2]=div2d(dual,n).hi;
    free(p);free(lhs);free(marginal);
}
