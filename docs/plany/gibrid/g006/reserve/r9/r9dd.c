/* Double-double check of the binary64 loss matrix and exported certificates.
 * Arithmetic with fma residuals. No fast-math, no dependence on long double.
 */
#include <math.h>

typedef struct { double hi,lo; } pair;
static inline pair one(double x) { return (pair){x,0}; }
static inline pair sum(double x,double y){
    double h=x+y, p=h-x;
    return (pair){h, (x-(h-p))+(y-p)};
}
static inline pair add(pair x,pair y){
    pair a=sum(x.hi,y.hi);
    return sum(a.hi,(a.lo+x.lo)+y.lo);
}
static inline pair mult(pair x,pair y){
    double h=x.hi*y.hi;
    return sum(h,fma(x.hi,y.hi,-h)+(x.hi*y.lo+x.lo*y.hi));
}
static inline pair ratio(pair x,pair y){
    double h=x.hi/y.hi;
    return sum(h,((fma(-h,y.hi,x.hi)+x.lo)-h*y.lo)/y.hi);
}
static inline pair power(pair x){
    if(x.hi < -1076) return one(0);
    int e=(int)nearbyint(x.hi);
    pair residual=add(x,one(-e));
    pair step=mult(residual,(pair){0x1.62e42fefa39efp-9,0x1.abc9e3b39803fp-64});
    pair term=one(1);
    /* exp(ln(2) (x-e)/256), Taylor polynomial then 8 squarings. */
    for(int j=10;j>=1;--j) term=add(one(1),ratio(mult(step,term),one(j)));
    for(int j=0;j<8;++j) term=mult(term,term);
    return (pair){scalbn(term.hi,e),scalbn(term.lo,e)};
}
void check(int n,int m,double s,const double *loss,const double *minima,
           const double *q,const double *loga,pair *buf,pair *z,pair *marg,
           pair *lhs,pair *excess) {
    for(int i=0;i<n;++i){
        pair E=one(0);
        pair fac=power(add(one(loga[i]),mult(one(-s),one(minima[i]))));
        for(int j=0;j<m;++j){
            pair x=sum(loss[i*m+j],-minima[i]);
            pair K=power(mult(one(-s),x));
            lhs[j]=add(lhs[j],mult(K,fac));
            buf[j]=mult(K,one(q[j]));
            z[i]=add(z[i],buf[j]);
            E=add(E,mult(buf[j],x));
        }
        for(int j=0;j<m;++j) marg[j]=add(marg[j],ratio(buf[j],z[i]));
        *excess=add(*excess,ratio(E,z[i]));
    }
}
void sample(double a,pair *y){ *y=power(one(a)); }
