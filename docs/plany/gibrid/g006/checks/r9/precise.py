from audit import *
import ctypes as ct
lib=ct.CDLL(str(HERE/'dd.dylib'))
pointer=np.ctypeslib.ndpointer(np.float64,flags=['C_CONTIGUOUS'])
lib.probe.argtypes=[ct.c_double,pointer]
lib.evaluate.argtypes=[ct.c_int,ct.c_int,pointer,ct.c_double,pointer,pointer,pointer,pointer]
lib.evaluate.restype=None
lib.probe.restype=None


def synthetic():
    with localcontext() as ctx:
        ctx.prec=60
        for x in [-689.,-650.,-130.,-10.5,-1.,-.3,0.,.1,1.,2.,6.,22.]:
            p=np.empty(4)
            lib.probe(x,p)
            ref=Decimal(x).exp()
            result=Decimal(float(p[0]))+Decimal(float(p[1]))
            if x==-689.:
                # The residual is subnormal. Check closest possible low component exactly.
                assert float(ref-Decimal(float(p[0])))==p[1]
            else:assert abs(result/ref-1)<Decimal('1e-27')
            assert abs((Decimal(float(p[2]))+Decimal(float(p[3])))-Decimal(x))<Decimal('1e-27')
    y=np.zeros(3);h=np.zeros(2)
    lib.evaluate(2,2,np.array([[0.,1.],[1.,0.]]),2.,np.array([.5,.5]),np.log2(np.array([1.6,1.6])),y,h)
    np.testing.assert_allclose(y,[.2,1+.2*math.log2(.2)+.8*math.log2(.8),math.log2(1.6)],atol=1e-15,rtol=0)
    np.testing.assert_allclose(h,1.,atol=1e-15,rtol=0)
    print('PASS two-double probes against Decimal and symmetric channel',flush=True)


def check(L,groups,s,q,loga,D):
    total=np.zeros(3);extreme=[]
    for g,(sl,p,mass) in enumerate(groups):
        assert np.all(p==p[0])
        h=np.empty(L.shape[1]);y=np.empty(3)
        lib.evaluate(len(p),len(h),np.ascontiguousarray(L[sl]),s,np.ascontiguousarray(q[g]),np.ascontiguousarray(loga[sl]),y,h)
        assert np.isfinite(h).all() and np.min(h)>=0 and h.max()<=1-1.e-10
        extreme.append(h.max())
        total+=mass*y
    total[2]-=s*D
    return (*total,max(extreme))


def run(folder):
    synthetic()
    f,y,labels=sources()
    output=[]
    for decoder in ('index','rank','grid'):
        L=loss_table(f,y,decoder)[1]
        for mode in ('all','ticker'):
            groups=partition(L,*groupings(labels,mode))
            row=pd.read_csv(folder/'summary.csv').query('decoder==@decoder and mode==@mode').iloc[0]
            with np.load(folder/f'{decoder}_{mode}.npz') as c:
                for step in sorted({int(row.best_lower),int(row.best_upper)}):
                    s=c['s'][step]
                    loss,info,dual,max_lhs=check(L,groups,s,c['q'][step],c['loga'][step],D)
                    if step==row.best_lower:assert abs(dual-PAD-row.lower)<2.e-12
                    if step==row.best_upper:assert abs(info+PAD-row.upper)<2.e-12 and loss<=D
                    output.append(dict(decoder=decoder,mode=mode,step=step,s=s,loss=loss,info=info,dual=dual,max_lhs=max_lhs))
                    print(output[-1],flush=True)
    label='own' if folder==HERE else 'primary'
    pd.DataFrame(output).to_csv(HERE/f'double_double_{label}.csv',index=False)
    print('PASS',label,len(output),'extremal certificates')


if __name__=='__main__':run(RES/'r9/out' if '--primary' in sys.argv else HERE)
