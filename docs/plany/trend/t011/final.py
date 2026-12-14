"""Summarise already saved results, with no fitting or new evaluation windows."""
import json
from control import Fixed,np,pd,T,HERE,R50
from accept import accept,GOAL,FIELDS
from metrics import IT,check_peer


def read(path):
    return json.loads(path.read_text())


def risk_size(f):
    # Attribution of each signed size change in R52, without recalculating a decision.
    res={}
    for case in ('52A','52B','52C'):
        d=HERE/'R52'
        p=np.load(d/(case+'.npz'))
        out={}
        for factor in (.9,1.,1.1):
            gross=cost=0.
            for t in T:
                b=f.m.bars['H1'][t]
                old=f.base[t]
                extra=(p[t]-old)*factor
                weights=old+extra
                assert weights.min()>=0 and weights.max()<=1.5
                moves=np.diff(np.log(b.c))+np.log1p(b.div[1:]/b.c[1:])
                gross+=float((extra[:-1]*moves).sum())
                cost+=.0005*float((abs(np.diff(weights[:-1],prepend=0.))-abs(np.diff(old[:-1],prepend=0.))).sum())
            out[str(factor)]=(gross-cost)*100/21
        r=read(d/'detail.json')
        assert abs(out['1.0']-(r[case]['net']-r['base']['net'])/7)<1e-10
        res[case]=out
    return res


def dsr(count):
    stats=read(R50.parent/'sign/RESULT.json')['DSR_and_entries']
    out={}
    for s,x in stats.items():
        ref=x['DSR'][1]
        sd=np.sqrt(ref['variance']/2)
        def value(n):
            return IT.K2.dsr(x['sharpe_unrounded'],[-sd,sd],x['T'],x['skew'],x['kurt_nonexcess'],n_trials=n)[0]
        assert abs(value(2907)-ref['DSR'])<1e-10
        out[s]=value(count)
    return out


def main():
    periods=read(R50/'RESULT.json')['periods']
    gates=accept(periods,R50/'S4.parquet',True)
    audit=read(HERE/'account_audit/RESULT.json')
    assert gates['passed']==15 and audit['candidates_checked']==27
    assert audit['max_daily_error']<1e-10
    rows=[]
    for n in range(51,60):
        d=HERE/f'R{n}'
        check_peer(n)
        a=read(d/'result.json')
        b=read(d/'detail.json')
        for k,r in a.items():
            m=r['metrics']
            g=r['gate']
            v=b[k]
            assert len(r['fail']) and r['u6']['n']==155
            assert g['q3'] is None or g['q3']<=0
            rows.append(dict(id=k,attempt=2774+len(rows)+1,trial=2693+len(rows)+1,
                sharpe=m['full']['sharpe'],annual_pct=m['full']['ret'],dd=m['full']['dd'],wr=m['full']['wr'],
                delta_pp=m['full']['dr'],H1=m['h1']['dr'],H2=m['h2']['dr'],next_pp=m['full']['dn'],
                months1=g['h1']['months'],months2=g['h2']['months'],stocks1=g['h1']['stocks'],stocks2=g['h2']['stocks'],
                min_leave_year=min(m['omit'+str(y)]['dr'] for y in range(2015,2022)),min_leave_stock=v['omit_min'],
                Q3=g['q3'],Q27=g['q27'],left95=v['interval'][0],right95=v['interval'][1],
                equal_exposure_pp_year=v['equal_exposure']/7,exposure_pct=100*v['exposure'],
                portfolio_dd=v['portfolio_dd'],joint_loss=v['joint'],rho_S4=v['rho4'],
                **v['annual_delta'],fee_pp=v['trade']['fees'],same_U6=bool(r['u6']['blocked']),
                K=m['full']['K'],fail=','.join(r['fail']),opened=False))
    reg=pd.DataFrame(rows)
    reg.to_csv(HERE/'attempts.csv',index=False)
    assert reg.shape[0]==27 and not reg.opened.any()
    c=reg[(reg.H1>0)&(reg.H2>0)]
    assert list(c.id)==['52B','52C','57C','58B']
    size=risk_size(Fixed())
    summary=dict(control=gates,dev_attempts=2801,variants=2720,new_attempts=len(rows),
        passed=0,opens_added=0,opens_total=131,historical_views=2,
        control_dsr_N2934=dsr(2934),sizing_sensitivity=size,positive_both=c.id.tolist(),
        next_control='131',max_daily_error=audit['max_daily_error'])
    (HERE/'decision.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['control_dsr_N2934'],size)
    print(c[['id','equal_exposure_pp_year','next_pp','no_top','min_leave_stock','min_leave_year']].round(4))


if __name__=='__main__':main()
