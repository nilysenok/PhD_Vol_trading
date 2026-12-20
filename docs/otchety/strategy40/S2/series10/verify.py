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


def audit(p,name,n,output,folder,subset=None):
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
    from importlib import import_module
    methods=vars(import_module(f'series10.verify{n}'))
    p.archive=loc
    entry=methods['verify'+str(n)](p,sig)
    active_ref,ref=read(p.days)
    p.payouts={}
    for v in payouts().itertuples():
        d=(p.calendar<=v.last_cum_date).sum()-p.first
        key=d,NAMES.index(v.ticker)
        p.payouts[key]=p.payouts.get(key,Fraction(0))+Fraction(str(v.dps_rub))
    totals,errors,checks={},[],{}
    for sc,cfg in SCENARIOS.items():
        if subset is not None and sc not in subset:
            continue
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
        time={}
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
            assert v['daily']==[r.sum()/100 for r in np.split(net,[p.split])]
            money[k]=net
            time[k]=exp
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
        for left,v in report['extra'].items():
            for field,t in v.items():
                if field.startswith('vs_'):
                    delta=money[left]-money[field[3:]]
                    assert t['daily']==[a.sum()/100 for a in np.split(delta,[p.split])]
        if hasattr(p,'prove_pairs'):
            p.prove_pairs(books,report['extra'],cfg)
        for k,d,shift in result['pairs']:
            for label,table in [('cut',money[k]),('delta_cut',money[k]-money[d])]:
                assert stress(table,p.split)==report['extra'][k][label]
                col='minus3' if label=='cut' else 'minus3delta'
                dates=sorted(range(len(table)),key=lambda i:-int(table[i].sum()))
                filtered=table.copy()
                filtered[dates[:3]]=0
                assert report['extra'][k][col]==[x.sum()/100 for x in np.split(filtered,[p.split])]
            if 'comparison' in report['extra'][k]:
                excess=[]
                for l in (k,d):
                    paid=np.where(np.isfinite(indexed[l]),debit[l],0)
                    excess.append([(np.nansum(x),float(y.sum())) for x,y in
                                   zip(np.split(indexed[l],[p.split]),np.split(paid,[p.split]))])
                comp=[min(x,y)*(v/max(1,x)-w/max(1,y))/100 for (v,x),(w,y) in zip(*excess)]
                assert np.allclose(comp,report['extra'][k]['comparison'],atol=1.e-6,rtol=0)
            for part,ids in enumerate((slice(None,p.split),slice(p.split,None))):
                x,y=[time[key][ids].sum(axis=1).sum() for key in (k,d)]
                actual=report['extra'][k]['exposure'][part]
                if min(x,y)<=0:
                    assert actual is None
                else:
                    gap=money[k][ids].sum()*min(1,y/x)-money[d][ids].sum()*min(1,x/y)
                    assert abs(gap/100-actual)<1e-6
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
    if subset is not None:
        return record
    write(output/'audit.json',record)
    print(name,record['comparisons'],max(errors),totals['base'])
