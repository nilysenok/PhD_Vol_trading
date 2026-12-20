"""Execute disjoint scenario sets on copies of one checked development panel."""
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from multiprocessing import get_context
import json
import numpy as np
from k12dev import TEMP,sha,write
from book import SCENARIOS
from performance import metrics,contrast,judge
from series02.reference import read
from series04.runner import parts,decide
from series05.runner import enriched
from series07.at_open import mixed
from .verify import audit as check


def slices():
    names=tuple(SCENARIOS)
    groups=tuple(names[i::3] for i in range(3))
    assert len(names)==11 and sum('base' in g for g in groups)==1
    assert sorted(sum(groups,()))==sorted(names)
    return groups


def distribute(fn,*args):
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('spawn')) as pool:
        workers=[pool.submit(fn,*args,g) for g in slices()]
        return [job.result() for job in workers]


def calculate(p,n,output,subset):
    module=enriched(import_module(f'series09.rules{n}'))
    rules=module.rules(p)
    pairs=module.PAIRS
    fields={}
    for k,r in rules.items():
        if hasattr(p,'origin'):
            fields[k+'origin']=p.origin[k][p.first:]
            fields[k+'release']=p.release[k][p.first:]
        if hasattr(p,'episode'):
            fields[k+'episode']=p.episode[k][p.first:]
        if hasattr(p,"trigger"):
            fields[k+"trigger_day"]=p.trigger[k][p.first:]
        fields[k+"entry"]=p.entries[k][p.first:]
        for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
            fields[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
    from hashlib import sha256
    fingerprint={k:(x.shape,x.dtype.str,sha256(x.tobytes()).digest()) for k,x in fields.items()}
    if 'base' in subset:
        np.savez_compressed(output/'signals.npz',days=p.days.values,rf=p.rf,**fields)
    scenarios={}
    attribution={}
    for name in subset:
        cfg=SCENARIOS[name]
        b=getattr(module,'trade',mixed)(p,rules,cfg,module.GROUPS)
        np.savez_compressed(output/(name+'.npz'),**b)
        a,m={},{}
        for k,row in b.items():
            a[k],m[k]=metrics(p,rules[k],row,cfg)
            a[k]['missed_deadline']=((row['q']>0)&(row['sell']>row['due'])).sum()
        if name=='base':
            live,ref=read(p.days)
            for k,row in m.items():
                active=row['active'].any(1)
                net=row['net'].sum(1)
                common=active&live
                own=active&~live
                attribution[k]=dict(dates=common.sum(),net=net[common].sum()/100,bi=ref[common].sum(),
                    additional=own.sum(),outside=net[own].sum()/100,bi_only=ref[live&~active].sum(),
                    empty=(~active&~live).sum())
        t={k:contrast(p,m[k],m[d],cfg,offset,name=='base') for k,d,offset in pairs}
        scenarios[name]=dict(arms=a,tests=t,extra=parts(p,b,m,module,cfg))
    spec={k:[u.entry,u.end,u.exit,u.budget] for k,u in rules.items()}
    return scenarios,attribution,spec,fingerprint


def collect(results):
    main,=filter(lambda z:'base' in z[0],results)
    assert all(v[2:]==main[2:] for v in results)
    sc={k:v for batch,*_ in results for k,v in batch.items()}
    assert len(sc)==sum(len(z[0]) for z in results)==len(SCENARIOS)
    return {k:sc[k] for k in SCENARIOS},main[1],main[2]


def run(p,module,output,n):
    scenarios,attr,spec=collect(distribute(calculate,p,n,output))
    judge(scenarios,module.PAIRS,n)
    result=dict(number=n,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=scenarios)
    decide(result,module)
    result['reference_sha']=sha(TEMP/'calendar02a'/'reference.npz')
    result['attribution']=attr
    write(output/'summary.json',result)
    print(result['decision'])
    for k,t in scenarios['base']['tests'].items():
        print(k,t['different'],[a for a,v in t['checks'].items() if not v])


def audit(p,name,n,output,folder):
    rows=distribute(check,p,name,n,output,folder)
    total={k:v for r in rows for k,v in r['totals'].items()}
    assert set(total)==set(SCENARIOS) and sum(len(r['totals']) for r in rows)==len(total)
    assert len(set((r['source'],r['summary']) for r in rows))==1
    base,=[r for r in rows if 'base' in r['totals']]
    assert base['bootstrap'] and not any(r['bootstrap'] for r in rows if r is not base)
    record=dict(base,max_error=max(r['max_error'] for r in rows),totals=total,
                comparisons=sum(r['comparisons'] for r in rows))
    write(output/'audit.json',record)
    print(name,record['comparisons'],record['max_error'],total['base'])


def compare(output,folder,ref):
    rec,=[r for r in map(json.loads,(folder/'journal.jsonl').read_text().splitlines())
          if r['state']=='COMPLETE' and r['id']==ref]
    published=rec['output']
    for k,digest in published.items():
        assert sha(TEMP/ref/k)==digest
    assert published=={a.name:sha(a) for a in output.iterdir()}
    print('MATCH',ref,len(published))
