"""Reconstruct source counts, zero witnesses and every diagnostic decision."""
from checks import *
from synthetic import PROJECT,sha256
from exact import F,loss,join
from collections import Counter
import math
out=HERE.parents[1]/'reserve/r12/out'
base=HERE/'calc0'

def validate():
    guard()
    manifest=read(out/'manifest.csv')
    n=0
    for r in manifest.itertuples():
        p=PROJECT/r.path
        if p.parent==out or p==out.parents[1]/"R12.md":
            assert p.suffix in (".csv",".txt",".md") and sha256(p.read_bytes()).hexdigest()==r.sha
            n+=1
    print('Non-code manifest PASS',n)
    codes=read(HERE/'aligned_codes.csv')
    labels=read(base/'labels.csv')
    obs=labels.merge(read(base/'forecasts.csv'),on=KEY+['ticker','date'],validate='one_to_one')
    ledger=read(HERE/'aligned_ledger.csv')
    proofs=read(out/'score_proofs.csv')
    original=read(out/'R12_EARLY_LEDGER.csv').reset_index(drop=True)
    checks=read(base/'checks.csv')
    decision=read(out/'decision.csv')
    keys=KEY+['kind','rule','ticker']
    original['ticker']=original.ticker.fillna('')
    ledger['ticker']=ledger.ticker.fillna('')
    x=original.set_index(keys)
    reports=[]
    zeros=[]
    for block,code in codes.groupby(KEY):
        branch,period,h=block
        key=dict(zip(KEY,block))
        condition=lambda f:f[(f.branch==branch)&(f.block==period)]
        exposure=condition(obs)
        rows=condition(ledger)
        plan=code.iloc[0]
        ready=exposure[exposure.status=='ok']
        alternatives={r:[r] for r in ACTIONS}
        alternatives.update(Bbar=B,Ibar=I,R=(['U'] if plan.k==0 else ['U','A']))
        for r in rows.itertuples():
            src=x.loc[(*block,r.kind,r.rule,r.ticker)]
            assert src.status=='ok'
            for v in ('cold','N','k','alpha','q_count'):assert src[v]==plan[v]
            assert src.routing==plan.status
            regs=set(i for raw in r.rule.split('/') for i in alternatives[raw])
            assert src.loss_keys==';'.join(i for i in ACTIONS if i in regs)
            pool=exposure[exposure.ticker==r.ticker] if r.ticker else exposure
            for status in ('ok','zero','outside','unavailable'):
                assert src['n_'+status]==sum(pool.status==status)
        year=len(period)==4
        stats=rows[rows.kind=='contrast'].set_index('rule')
        for rule in CONTRAST:
            a,b=rule.split('/')
            indices=alternatives[b]
            gains={}
            for t,profile in ready.groupby('ticker'):
                if (profile[indices].eq(profile[a],axis=0)).all(axis=None):
                    zeros.append((*block,f'{rule} {t} m17'))
                    gains[t]=0
                elif rule in ('C/A','C/U'):
                    direct=join(loss(F(y)/F(x))-loss(F(y)/F(z)) for x,z,y in zip(profile[b],profile[a],profile.rv))
                    gains[t]=direct.sign()
            if len(gains)==17 and not any(gains.values()):
                assert stats.at[rule,'m17']==0
            if stats.at[rule,'m17']==0:
                zeros.append((*block,f'{rule}  m17'))
                if rule!='C/R':
                    for c in ('day','within'):
                        for t in ['']+NAMES:zeros.append((*block,f'{rule} {t} {c}'))
                for date in ready.tp.unique():zeros.append((*block,f'{rule} {date}'))
            if rule in ('C/A','C/U'):
                assert len(gains)==17
                stats.loc[rule,'nw']=sum(z==1 for z in gains.values())
        for hyp,tests in [('A',['A/U']),('B',['A/Bbar','I/Ibar']),('C',['C/R','C/A','C/U'])]:
            off=hyp=='C' and plan.status!='split'
            def report(test,val,ok,missing=False):
                status='unavailable' if missing or off else ('pass' if ok else 'fail')
                reports.append(dict(key,mechanism=hyp,test=test,value=val,status=status))
            if hyp=='C':report('split',plan.status,not off)
            for test in tests:
                r=stats.loc[test]
                report('change_'+test,r.changed,r.changed>0)
                report('gain_'+test,r.m17,r.m17>0)
                if test in ['C/A','C/U']:report('affected_wins_'+test,r.nw,r.nw>0)
                if test=='A/U':
                    report('part_K',r.K,r.K>0)
                    report('part_J',r.J,r.J>0)
                if year and hyp!='C':report('within_'+test,r.within,r.within>0)
            q=condition(checks).query('hyp==@hyp').iloc[0]
            shortage=False
            if year:
                use=tests if hyp!='C' else ['C/R']
                names=rows[rows.kind.eq('name')&rows.rule.isin(use)]
                possible=names.groupby('ticker').changed.min().sum()
                wins=names[names.changed.gt(0)&names.m17.gt(0)].groupby('ticker').size().eq(len(use)).sum()
                assert wins==q.n
                shortage=possible<9
                report('names',wins,wins>=9,shortage)
            report('block',np.nan,q.passed,shortage)
    print('source keys, counts, metadata PASS',len(ledger))
    verify=Counter((r.branch,r.block,r.h,r.label) for r in proofs.itertuples())
    assert proofs.proof.eq('exact_cancellation').all() and proofs.nonzero_log_coefficients.eq(0).all()
    if verify!=Counter(zeros):
        print('zero proof extra',list((verify-Counter(zeros)).items())[:3],'absent',list((Counter(zeros)-verify).items())[:3])
    assert verify==Counter(zeros)
    print('identity zero proofs PASS',len(proofs))
    for hyp in 'ABC':
        for branch,threshold in [('E2016',3),('E2018',9)]:
            use=[r for r in reports if r['test']=='block' and r['branch']==branch and r['mechanism']==hyp and 'Q' in r['block']]
            n=sum(r['status']=='pass' for r in use)
            ready_count=sum(r['status']!='unavailable' for r in use)
            state='unavailable' if ready_count<threshold else ('pass' if n>=threshold else 'fail')
            for name,val in [('available',ready_count),('wins',n)]:
                reports.append(dict(branch=branch,block='internal',h=22,mechanism=hyp,test=name,value=val,status=state))
        gates=[r for r in reports if r['mechanism']==hyp and (r['test']=='wins' or (r['test']=='block' and len(r['block'])==4))]
        assert len(gates)==4
        accepted=all(r['status']=='pass' for r in gates)
        reports.append(dict(branch='both',block='all',h=22,mechanism=hyp,test='admission',value=int(accepted),status='pass' if accepted else 'fail'))
    pd.DataFrame(reports).to_csv(HERE/'criteria.csv',index=False)
    kk=KEY+['mechanism','test']
    a=pd.DataFrame(reports).set_index(kk,verify_integrity=True).sort_index()
    b=decision.set_index(kk,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    mask=a.status.ne(b.status)
    if mask.any():print('status mismatch',pd.concat([a[mask],b[mask]],axis=1).head(10))
    for u,v in zip(a.value,b.value):
        if pd.isna(u):assert pd.isna(v)
        elif isinstance(u,str):assert u==v
        else:assert abs(u-float(v))<1e-12 and np.sign(u)==np.sign(float(v)),(u,v)
    assert not mask.any()
    print('all decision fields PASS',len(a))

if __name__=="__main__":validate()
