"""Diagnostic attribution of completed trades. No alternative entry prices."""
import csv
import json
import sys
import numpy as np
from k12dev import TEMP,sha,attempt,write
from .runner import FOLDER


def split(x,y,mask):
    a=x[mask]
    b=y[mask]
    assert all(np.array_equal(a[field],b[field]) for field in ('day','j','buy','q','debit','o'))
    m=int(a['net'].sum())
    first=int((a['net']-a['next_net']).sum())
    base=int(b['net'].sum())
    day=int((a['future_net'][:,0]-b['future_net'][:,0]).sum())
    later=int(a['future_net'][:,1:].sum())
    assert m==base+day+later
    pressure=a['over_in']|a['over_out']
    return dict(n=len(a),net=m/100,first=first/100,short=base/100,
                day=day/100,later=later/100,added=(m-base)/100,
                pressure=pressure.sum(),pressured=a['net'][pressure].sum()/100,
                gross=a['gross'].sum()/100,fees=a['fee'].sum()/100,
                paid=a['debit'].sum()/100)


def analyse(out):
    files={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
           if r['state']=='COMPLETE'}
    saved=files['economics04a']
    assert sha(FOLDER/'SERIES.csv')==saved['SERIES.csv']
    runs={r['key']:r['run'] for r in csv.DictReader((FOLDER/'CONCENTRATION.csv').open())}
    modes=('base','b7','late','joint','b12')
    def book(key,scenario):
        run=runs[key]
        path=TEMP/run/(scenario+'.npz')
        assert sha(path)==files[run][path.name]
        return np.load(path,allow_pickle=False)
    keys={}
    for line in csv.DictReader((FOLDER/'SERIES.csv').open()):
        if min(float(line[s+'_cut_'+u]) for s in modes for u in ('early','late'))<=0:
            continue
        key=line['key']
        with book(key,'base') as b:
            keys[key]={(int(r['day']),int(r['j'])) for r in b[key[-1]] if r['q']>0}
    assert len(keys)==25
    n=keys['179B']
    diag=dict(union=len(set.union(*keys.values())),same=sum(v==n for v in keys.values()),
              matches={k:[len(v&n),len(v-n)] for k,v in keys.items()})
    for key in ('179B','217A'):
        diag[key]={}
        with book(key,'signals') as info:
            early=info['days']<np.datetime64('2019-01-01')
        for s in modes:
            with book(key,s) as b:
                x,y=b[key[-1]],b['D']
                extended=(x['q']>0)&(x['sell']!=y['sell'])
                other=(x['q']>0)&~extended
                assert (x['net'][other]==y['net'][other]).all()
                diag[key][s]={}
                for group,mask in [('extended',extended),('morning',other)]:
                    a=early[x['day']]
                    diag[key][s][group]={k:split(x,y,mask&w) for k,w in
                                           [('early',a),('late',~a),('all',a|~a)]}
    write(out/'COHORT.json',diag)
    print(diag['same'],diag['union'])
    for k in ('179B','217A'):
        for s in ('base','joint'):
            print(k,s,diag[k][s]['extended']['all'],diag[k][s]['morning']['all'])


if __name__=='__main__':
    files=['cohort.py','economics.py','SERIES.csv','CONCENTRATION.csv','RESULTS.csv']
    with attempt(sys.argv[1],files,FOLDER) as output:
        analyse(output)
