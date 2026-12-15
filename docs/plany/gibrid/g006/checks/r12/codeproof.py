"""Conservative ordering certificates using the independently frozen U,K."""
from checks import *
def verify(folder):
    guard()
    p=read(folder/'params.csv')
    x=read(folder/'codes.csv')
    records=[]
    q=p.pivot(index=KEY+['ticker','quarter'],columns="j",values=["U","K"])
    pool=q.xs('all',level='quarter').sort_index()
    t=x.set_index(KEY+['ticker']).sort_index()
    for name in ['U','I','A','odd','even']+B+I:
        f=pool.U*0 if name.startswith('I') else pool.U
        if name!='U':
            src=q.xs(name if name in ['odd','even'] else 'all',level='quarter').K.sort_index()
            if name in B+I:
                src=src.copy()
                src.iloc[:]=np.roll(src.to_numpy().reshape(-1,17,3),-int(name[1:]),axis=1).reshape(-1,3)
            f=f+src
        expected=f.idxmin(axis=1)
        vals=np.sort(f.to_numpy(),axis=1)
        gaps=vals[:,1]-vals[:,0]
        errors=np.abs(f.min(axis=1)-f.to_numpy()[np.arange(len(t)),t[name].map({5:0,22:1,63:2})])
        assert not ((expected!=t[name])&(errors>1e-14)).any()
        records.append(dict(name=name,n=len(t),min_gap=min(gaps),unclear=sum(gaps<=1e-14),different=sum(expected!=t[name])))
    pd.DataFrame(records).to_csv(HERE/'ordinals.csv',index=False)
    print('Independent interval choices compared with rounded summary ordering',sum(x['n'] for x in records),'unclear',sum(x['unclear'] for x in records))
    for k,g in x.groupby(KEY):
        assert len(g)==17
        assert np.array_equal(g['C'],np.where(g.odd==g.even,g.A,g.U))
        assert g.loc[g.odd==g.even].odd.eq(g.loc[g.odd==g.even].A).all()
        assert g.N.eq(sum(g.A!=g.U)).all() and g.k.eq(sum(g.C!=g.U)).all()
    print("Frozen codes PASS")
if __name__=="__main__":verify(HERE/sys.argv[1])
