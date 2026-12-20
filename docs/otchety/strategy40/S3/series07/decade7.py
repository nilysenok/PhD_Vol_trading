"""Ten completed trials. Signed public summaries only. No raw inputs or new simulations."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from thresholds import stamp


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def group(rows,j,keep):
    out=[]
    for line in rows:
        if line.startswith('| '+j+' |'):
            parts=[p.strip() for p in line.split('|')[1:-1]]
            if keep(parts):
                out.append(parts)
    return out


def summarize(last):
    log=list(csv.DictReader((HERE/'RESULTS.csv').open()))
    assert last in (319,329,339,349) and len(log)>=last-309
    views={}
    times=[]
    for n in range(last-9,last+1):
        row=log[n-310]
        path=HERE/row['report']
        assert row['plan_sha256']==sha(HERE/'PLAN.csv') and row['report_sha256']==sha(path)
        assert row['verification_sha256']==sha(HERE/row['verification'])
        runs=list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
        raw=HERE/f'out{n}.json'
        assert runs[-1]['event']=='COMPLETE' and runs[-1]['result']==sha(raw)
        output=json.loads(raw.read_text())
        rows=path.read_text().splitlines()
        history=list(map(json.loads,(HERE/f'time/round{n}.jsonl').read_text().splitlines()))
        assert history[0]['phase']=='docs' and history[-1]['phase']=='done'
        time=Counter()
        for a,b in zip(history,history[1:]):
            time[a['phase']]+=b['elapsed_s']
        time['total']=sum(time.values())
        times.append(time)
        for key,partial in zip('ABC',('DG','EI','FJ')):
            one=output['candidates'][key]
            h=group(rows,key,lambda p:len(p)==12 and p[2]=='H')
            others=group(rows,key,lambda p:len(p)==6 and p[1] in partial and p[2] in ('h1','h2'))
            values=group(rows,key,lambda p:len(p)==5 and p[1] in 'H'+partial and p[2] in ('h1','h2'))
            motion=group(rows,key,lambda p:len(p)==15)
            assert (len(h),len(others),len(values),len(motion))==(2,4,6,1)
            enough=all(int(p[7])>=12 and int(p[8])>=3 for p in h) and all(
                    int(p[3])>=12 and int(p[4])>=3 for p in others)
            delta=[float(p[3]) for p in values if p[1]=='H']
            relative=all(min(float(p[3]),float(p[4]))>0 for p in values)
            v=one['metrics']['main']['full']
            fees=group(rows,key,lambda p:len(p)==9 and p[1]=='H' and p[2] in ('h1','h2'))
            assert len(fees)==2
            views[f'{n}{key}']=dict(**{r:v[r] for r in ('sharpe','ret','dd','wr')},
                         enough=enough,relative=relative,nonpositive=one['bootstrap']['nonpositive'],
                         cost=sum(float(p[6]) for p in fees),delta=sum(delta),positive=min(delta)>0,
                         buys=tuple(map(int,motion[0][1::2])),record=one)
    for k in ('total','docs','code','synthetic','admission','calculate','verify','analysis','register','wait'):
        print(k,round(sum(t[k] for t in times),2),round(median(t[k] for t in times),2))
    print('buys',*[sum(a['buys'][i] for a in views.values()) for i in range(7)])
    for k in ('sharpe','ret','dd','wr','delta','nonpositive'):
        print(k,sorted([(a[k],name) for name,a in views.items()],reverse=k!='nonpositive')[:3])
    print('median delta, cost',median(v['delta'] for v in views.values()),median(v['cost'] for v in views.values()))
    for k in ('positive','enough','relative'):
        print(k,[name for name,v in views.items() if v[k]])
    print('enough positive',[name for name,v in views.items() if v['positive'] and v['enough']])
    def check(v,scenarios):
        return all(v['controls'][k]['trading_delta_pp'][s][h]>0
           for k in ('K0','K1') for h in ('h1','h2') for s in scenarios)
    stages=[stamp,lambda v:all(v['controls']['K0']['trading_delta_pp']['main'][h]>0 for h in ('h1','h2')),
            lambda v:check(v,['main']),lambda v:all(v['controls'][k]['equal_exposure'][h]['delta_pp']>0
                    for k in ('K0','K1') for h in ('h1','h2')),lambda v:check(v,['entry','exit','both']),
            lambda v:check(v,['main_double_fee','both_double_fee']),
            lambda v:not {'K0_omit_year','K0_omit_ticker'}.intersection(v['fail']),
            lambda v:not v['u6']['blocked'],lambda v:'K0_bootstrap' not in v['fail']]
    selected=views.copy()
    for step,fn in enumerate(stages):
        selected={k:v for k,v in selected.items() if fn(v['record'])}
        print(step,len(selected),list(selected) if len(selected)<10 else '')


if __name__=='__main__':
    summarize(int(sys.argv[1]))
