"""Only archived trades and the development calendar. No orders generated here."""
import csv
import json
import sys
import numpy as np
from k12dev import TEMP,sha,panel,attempt,write
from market import index
from book import SCENARIOS
from series04.economics import reconcile
from series04.rules180 import scale
from .runner import FOLDER
from .verify import stress


def filled(b):
    return b[b['q']>0]


def keyed(b):
    rows={(int(x['day']),int(x['j'])):x for x in b}
    assert len(rows)==len(b)
    return rows


def absolute_slot(r):
    return int(r['day'])*54+int(r['sell'])


def part(values):
    return [len(values),int(sum(int(r['net']) for r in values))/100]


def analyse(p,books,totals):
    a,d=books['257A'],books['257D']
    assert np.array_equal(a[['day','j','buy','q','o','debit']],d[['day','j','buy','q','o','debit']])
    assert np.all(a['sell']//54==4) and np.all(d['sell']//54==1)
    assert np.array_equal(a['net']-a['next_net'],d['net']-d['next_net'])
    cohort=keyed(a)
    initial=keyed(books['218A'])
    broad=set(keyed(books['236A']))
    traded=set(keyed(books['238B']))
    assert set(cohort)==broad|traded and set(cohort)<=set(initial)
    for k,r in cohort.items():
        assert all(initial[k][f]==r[f] for f in ('buy','sell','o','x'))
    first=part([initial[k] for k in cohort])
    other=part([initial[k] for k in set(initial)-set(cohort)])
    delta=a['net']-d['net']
    day=a['future_net'][:,0]-d['future_net'][:,0]
    later=a['future_net'][:,1:].sum(1)
    assert np.array_equal(delta,day+later)
    ids=list(cohort)
    groups={}
    for name,group in [('broad',broad-traded),('traded',traded-broad),('both',broad&traded)]:
        use=np.array([k in group for k in ids])
        groups[name]=dict(long=part(a[use]),short=part(d[use]),delta=delta[use].sum()/100)
    extra_interest=sum(r['debit']*p.rf[r['day']+2:r['day']+5].sum()/100 for r in a)
    assert abs(extra_interest-(totals['257A']['interest']-totals['257D']['interest']))<1e-5
    clean=~(a['over_in']|a['over_out']|d['over_in']|d['over_out'])
    def compare(m):
        x,y=a[m],d[m]
        cash=reconcile(x,p)['net']-reconcile(y,p)['net']
        assert cash.sum()==delta[m].sum()
        return dict(n=len(x),net=cash.sum()/100,cut=stress(cash,p.split),
                    excess=(scale(p,x)-scale(p,y))[:,0],early=day[m].sum()/100,later=later[m].sum()/100)
    full=compare(np.ones(a.shape,bool))
    assert full['cut']==totals['257A']['delta_cut']
    assert np.allclose(full['excess'],totals['257A']['short'])
    new=books['251C']
    prior=keyed(books['251D'])
    assert set(prior)==set(initial)
    fresh=[]
    names=set()
    for r in new:
        i,j=int(r['day']),int(r['j'])
        if (i,j) in prior:
            assert np.array_equal(r,prior[i,j])
            continue
        origins=[(i-h,j) for h in (2,3) if (i-h,j) in prior]
        key,=origins
        assert key not in names and prior[key]['sell']//54==1
        names.add(key)
        assert i+r['sell']//54==key[0]+4
        fresh.append((r,key in cohort,key in cohort and absolute_slot(r)==absolute_slot(cohort[key])))
    assert len(names)+len(prior)==len(new)
    added=np.array([r for r,_,_ in fresh],dtype=new.dtype)
    assert added['net'].sum()==new['net'].sum()-books['251D']['net'].sum()
    assert stress(reconcile(added,p)['net'],p.split)==totals['251C']['delta_cut']
    same=[r for r,m,_ in fresh if m]
    clean_new=added[~(added['over_in']|added['over_out'])]
    return dict(initial=first,remainder=other,resize=(a['net'].sum()/100-first[1]).round(2),
                groups=groups,all=full,clean=compare(clean),extra_interest=extra_interest,
                again=dict(total=part(added),origin257=part(same),
                           same_end=part([r for r,_,m in fresh if m]),
                           excess=scale(p,added)[:,0],normal=part(clean_new),normal_excess=scale(p,clean_new)[:,0]))


def report(out):
    hist={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
          if r['state']=='COMPLETE'}
    files={r['key'][:3]:r['run'] for r in csv.DictReader((FOLDER/'CONCENTRATION.csv').open())}
    def path(n,name):
        run=files[n]
        src=TEMP/run/name
        assert sha(src)==hist[run][name]
        return src
    p=panel()
    index(p)
    results={}
    for name in SCENARIOS:
        books,totals={},{}
        for key in ('257A','257D','218A','236A','238B','251C','251D'):
            n,k=key[:3],key[-1]
            with np.load(path(n,name+'.npz')) as file:
                x=books[key]=filled(file[k])
            summary=json.loads(path(n,'summary.json').read_text())['scenarios'][name]
            assert round(100*summary['arms'][k]['net'])==x['net'].sum()
            totals[key]=summary['extra'][k]
        results[name]=analyse(p,books,totals)
    write(out/'CONTINUATION.json',results)
    print(len(results))


if __name__=='__main__':
    files=['attribution.py','ATTRIBUTION.md','runner.py','verify.py','CONCENTRATION.csv','../market.py',
           '../book.py','../series04/economics.py','../series04/rules180.py']
    with attempt(sys.argv[1],files,FOLDER) as out:
        report(out)
