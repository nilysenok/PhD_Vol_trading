"""Rebuild the four-dimensional frontier and verify reported S2 totals. No market input."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import math

HERE=Path(__file__).parent
PINS={
    'feasible383_01':'b3df11b76179154392c49c275d2d9375273f64f776f7fcaf66f9d855eacac8aa',
    'precision383_01':'07494b02fdd30337674f048f8d402d266e7907c9ef0680e1b46b203c1800036c',
    'legs_02':'f7921b80da72ffb2bd6454b9a5490a59158c81c12d37e2683a62950e6e8b3b05',
    'ay_path_01':'b535e2fd1fa1e480b42ae4c0ee9633baeb3d1c210de54452f4357f94887095c5',
}
YEARS=2471/365.25
TARGET=440000*YEARS


def need(v):
    if not v:
        raise ValueError('inconsistent signed summary')


def journal(name):
    data=(HERE/(name+'.jsonl')).read_bytes()
    need(sha256(data).hexdigest()==PINS[name])
    rows=list(map(json.loads,data.splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS')
    return rows


def front(rows):
    a={r['id']:(r['annual_pct'],-r['drawdown_pct'],r['sharpe'],r['positive_pct']) for r in rows}
    return {i for i,v in a.items() if not any(w!=v and all(x>=y for x,y in zip(w,v)) for w in a.values())}


def table():
    data=journal('feasible383_01')
    rows=[r for row in data if row['event']=='ROUND' and row['number']<=377 for r in row['arms']]
    need([r['id'] for r in rows]==[str(n)+tag for n in range(58,378) for tag in 'ABC'])
    f,=[r for r in data if r.get('last')==377 and r['event']=='FRONT']
    sufficient=[r for r in rows if r['powered']]
    allset=front(rows)
    covered=front(sufficient)
    need(allset==set(f['limits']) and covered==set(f['covered_limits']))
    times=Counter(r['times'] for r in rows)
    need((len(allset),len(covered),len(sufficient),len(times),len({r['cash'] for r in rows}))==(70,54,823,877,957))
    need(sum(c>1 for c in times.values())==34)
    for k,column,mask in [('sharpe','sharpe',rows),('annual','annual_pct',rows),('gross','gross_pct',rows),
                          ('dd_annual','annual_pct',[r for r in rows if r['drawdown_pct']<=4.8]),
                          ('ratio','ratio',[r for r in rows if r['ratio'] is not None])]:
        winner=max(mask,key=lambda x:x[column])
        need(f[k]==[winner['id'],winner[column]])
    need(max(r['gross'] for r in rows)/100<TARGET)
    need(max(r['sharpe'] for r in sufficient)==next(r['sharpe'] for r in rows if r['id']=='193A'))
    out=StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    fields=['id','powered','annual_pct','drawdown_pct','sharpe','positive_pct','ratio','gross_pct','exposure_pct',
            'trades','times','cash']
    writer.writerow([*fields,'front','covered_front','same_time_count','net_rub','gross_rub','first_rub','second_rub',
                     'trades_per_year','net_per_trade','required_per_trade','max_cost_bps','required_bps','required_n'])
    for r in rows:
        t=r['trades']
        q=r['debit']
        need(r['gross']>=r['net'])
        val=lambda x:f'{x/100:.2f}'
        writer.writerow([*(r[f] for f in fields),r['id'] in allset,r['id'] in covered,times[r['times']],
                         val(r['net']),val(r['gross']),val(r['first']),val(r['net']-r['first']),t/YEARS,
                         r['net']/100/t if t else '',TARGET/t if t else '',
                         (r['gross']-100*TARGET)*1e4/q if q else '',TARGET*1e6/q if q else '',
                         math.ceil(TARGET*100*t/r['net']) if r['net']>0 else ''])
    return out.getvalue()


def summaries():
    p=journal('precision383_01')
    results={k:v for r in p if r['event']=='RESULT' for k,v in r['values'].items()}
    need(len(results)==981 and p[-1]['rejections']==p[-1]['prior']==['98C'])
    need(results['98C']['tail']==[0,10] and results['98C']['holm_lower']==981*11 and
         results['98C']['used']==1980000 and sum(v['used'] for v in results.values())==25580000)
    legs=journal('legs_02')
    for r in legs:
        if r['event']=='PART':
            need(r['loss'][0]==0 and r['shared'][0]=={'all':8,'first':5,'second':3}[r['name']])
            for i in [1,2,3]:
                need(abs(r['all'][i]-sum(r[k][i] for k in ('ay_only','bf_only','shared')))<1e-6)
        if r['event']=='COMPARE':
            need(r['minutes']['buy']=={'10':42,'20':1} and r['minutes']['signal']=={'10':76,'20':3})
        if r['event']=='CLOCK':
            need(r['active']['days']==47 and r['all']['days_all17_ten']==1709)
    q=journal('ay_path_01')[-2]
    arms=q['groups']
    for group in (q['by_name'],q['by_year'],[arms['first'],arms['late']],[arms['due'],arms['early_exit']]):
        seq=list(group.values()) if isinstance(group,dict) else group
        for k,v in arms['all'].items():
            need(abs(sum(r[k] for r in seq)-v)<1e-6)
    need(q['counts']['nights']=={'4':1,'5':42} and arms['all']['n']==43)
    need(round(arms['all']['residual_f'])==363571 and round(arms['cross']['residual_f'])==191725)


if __name__=='__main__':
    summaries()
    data=table()
    path=HERE/'frontier.csv'
    if sys.argv[1:]==['--write']:
        with path.open('x') as out:
            out.write(data)
    need(path.read_bytes()==data.encode())
    print('PASS 960, 70/54, 981, 43')
