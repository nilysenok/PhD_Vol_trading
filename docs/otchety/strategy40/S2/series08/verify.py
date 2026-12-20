"""Independent schedule, cash and exclusions, using the archived fractional ledger."""
import json
from fractions import Fraction
import numpy as np
from k12dev import TEMP,sha,write,NAMES
from book import SCENARIOS
from audit import check_metrics,sampling
from rules65 import read as payouts
from series02.reference import read
from series04.verify import replay,settled,reserve


from series05.verify import stress,split_replay


def order_totals(v,a,cfg):
    status=a['status']
    debit=round(a['fill_requested']*max(1,a['orders']*cfg.reserve))
    return dict(v,refused=status.get('guard',0),no_open=status.get('no_open',0),
                unposted=status.get('filter',0),debit=debit/100)


def audit(p,name,n,output,folder):
    records=[x for x in map(json.loads,(folder/'journal.jsonl').read_text().splitlines()) if x['id']==name]
    assert [x['state'] for x in records]==['START','COMPLETE']
    loc=TEMP/name
    for k,v in records[1]['output'].items():
        assert sha(loc/k)==v
    result=json.loads((loc/'summary.json').read_text())
    assert result['number']==n and result['reference_sha']==sha(TEMP/'calendar02a'/'reference.npz')
    with np.load(loc/'signals.npz') as data:
        sig=dict(data)
    assert np.array_equal(sig['days'],p.days.values) and np.array_equal(sig['rf'],p.rf)
    from . import verify_horizon
    methods=vars(verify_horizon)
    if n>=347:
        from . import verify_fixed
        methods=vars(verify_fixed)
    if n>=350:
        from . import verify_restart
        methods=vars(verify_restart)
    if n>=354:
        from . import verify_extend
        methods=vars(verify_extend)
    if n>=358:
        from . import verify_dynamic
        methods=vars(verify_dynamic)
    if n>=360:
        from . import verify_crowd
        methods=vars(verify_crowd)
    if n>=362:
        from . import verify_split
        methods=vars(verify_split)
    if n==364:
        methods=vars(verify_horizon)
    if n>=365:
        from . import verify_priority
        p.archive=loc
        methods=vars(verify_priority)
    if n==368:
        from . import verify_crowd
        methods=vars(verify_crowd)
    if n>=369:
        from . import verify_panel
        methods=vars(verify_panel)
    if n==371:
        from . import verify_dynamic
        methods=vars(verify_dynamic)
    if n>=372:
        from . import verify_hours
        methods=vars(verify_hours)
    if n>=375:
        from . import verify_merge
        methods=vars(verify_merge)
    entry=methods['verify'+str(n)](p,sig)
    active_ref,ref=read(p.days)
    p.payouts={}
    for v in payouts().itertuples():
        d=(p.calendar<=v.last_cum_date).sum()-p.first
        key=d,NAMES.index(v.ticker)
        p.payouts[key]=p.payouts.get(key,Fraction(0))+Fraction(str(v.dps_rub))
    totals,errors,checks={},[],{}
    for sc,cfg in SCENARIOS.items():
        p.scenario=cfg
        report=result['scenarios'][sc]
        with np.load(loc/(sc+'.npz')) as file:
            books=dict(file)
        if hasattr(p,'calendar_proof'):
            with np.load(loc/('calendar_'+sc+'.npz')) as file:
                p.calendar_proof(books,cfg,dict(file))
        if hasattr(p,'snapshot'):
            p.snapshot(books,cfg)
        if getattr(p,'training',False):
            p.history=books['D']
        wallets={k:settled(b,cfg,len(p.days)) for k,b in books.items()}
        totals[sc]={}
        money={}
        indexed={}
        debit={}
        for k,b in books.items():
            group,=[g for g in result['groups'] if k in g]
            funds=np.minimum(cfg.reserve,np.min([wallets[t] for t in group],axis=0))
            if hasattr(p,'withheld'):
                funds=funds-p.withheld(k,cfg)
            restore=split_replay if isinstance(entry[k],np.ndarray) else replay
            current,slots=sig,entry[k]
            if hasattr(p,'reschedule'):
                current,slots=p.reschedule(k,b,cfg,funds,sig)
            net,exp,active,r,cost,claims=restore(p,current,b,k,cfg,slots,funds)
            errors.append(check_metrics(p,cfg,net,exp,active,report['arms'][k]))
            v=report['extra'][k]
            if hasattr(p,'proof'):
                p.proof(k,b,order_totals(v,report['arms'][k],cfg) if n>=330 else v)
            assert abs(cost-v['interest'])<1.e-6 and claims==round(100*v['claims'])
            assert np.allclose(v['market'],[np.nansum(x)/100 for x in np.split(r,[p.split])],atol=1.e-6,rtol=0)
            totals[sc][k]=[len(b),active.sum(),net.sum()]
            money[k]=net
            indexed[k]=r
            debit[k]=np.zeros_like(net)
            debit[k][b['day'],b['j']]=b['debit']
            assert len(set(zip(b['day'],b['j'])))==len(b)
            if sc=='base':
                a=result['attribution'][k]
                same=active.any(1)&active_ref
                own=active.any(1)&~active_ref
                assert (a['dates'],a['additional'])==(same.sum(),own.sum())
                assert net[same].sum()==round(100*a['net']) and net[own].sum()==round(100*a['outside'])
                assert abs(ref[same].sum()-a['bi'])<1.e-6
                assert abs(ref[~active.any(1)].sum()-a['bi_only'])<1.e-6
        if hasattr(p,'prove_pairs'):
            p.prove_pairs(books,report['extra'],cfg)
        for k,d,shift in result['pairs']:
            for label,table in [('cut',money[k]),('delta_cut',money[k]-money[d])]:
                assert stress(table,p.split)==report['extra'][k][label]
            if 'comparison' in report['extra'][k]:
                excess=[]
                for l in (k,d):
                    paid=np.where(np.isfinite(indexed[l]),debit[l],0)
                    excess.append([(np.nansum(x),float(y.sum())) for x,y in
                                   zip(np.split(indexed[l],[p.split]),np.split(paid,[p.split]))])
                comp=[min(x,y)*(v/max(1,x)-w/max(1,y))/100 for (v,x),(w,y) in zip(*excess)]
                assert np.allclose(comp,report['extra'][k]['comparison'],atol=1.e-6,rtol=0)
            daily=(money[k]-money[d]).sum(axis=1)
            t=report['tests'][k]
            unit=cfg.capital//100
            assert np.allclose([a.mean()/unit for a in np.split(daily,[p.split])],t['halves'])
            if sc=='base':
                checks[k]={}
                for size in (10,21,42):
                    lb,pv=sampling(daily+round(shift*unit),p.split,size)
                    checks[k][size]=(lb/unit,pv)
                    other=t['blocks'][str(size)]
                    assert abs(lb/unit-other['lb'])<1.e-10 and pv==other['p']
    record=dict(source=name,summary=sha(loc/'summary.json'),max_error=max(errors),totals=totals,
                bootstrap=checks,comparisons=len(errors)*4)
    write(output/'audit.json',record)
    print(name,record['comparisons'],max(errors),totals['base'])


