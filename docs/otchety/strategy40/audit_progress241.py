"""Cross-check new S2/S3 runs against the prior signed snapshot, with no price inputs."""
import json

from audit_progress232 import records as previous
from audit_trend import HERE, need, signed

PINS = {
    'development_24':'d5b531ba2c1644bb6baea59a3d7567ee590857ad9fd713c589bdd6d8d5527bb3',
    'resample241_01':'0caa44c545644ef38bcb0fcd1d69a06d0121ef556f886b7601a71611e8e39eab',
    'reversal346_01':'7fc74ceae21497cd9394487afb1c00acfadd1c958144beb9baf7e37dfc8f34cf',
    'trend241_01':'0d982a3685f7aa6d0bd32648b3282f25693fd2d1dbf8061efbda4c6bdf280e84',
}


def records(key,prior=None):
    rows=list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS' and
         all(r.get('calls',0)==0 for r in rows),key)
    for r in rows:
        r.pop('utc',None)
    current=rows[1:-1]
    if prior:
        old=previous(prior)
        need(current[:len(old)]==old and len(current)>len(old),prior)
    return current


def split(rows):
    by_series={(r['strategy'],r['series']):r['rows'] for r in rows}
    keys=[('S2',i) for i in range(1,9)]+[('S3',i) for i in range(1,6)]
    need(len(rows)==len(keys) and set(by_series)==set(keys),'series')
    for prior in previous('development_23'):
        old=prior['rows']
        need(by_series[prior['strategy'],prior['series']][:len(old)]==old,'previous metrics')
    for key in keys:
        strategy,series=key
        first=(58 if strategy=='S2' else 70)+40*(series-1)
        n={('S2',8):9,('S3',5):12}.get(key,40)
        need([r['id'] for r in by_series[key]]==[str(i)+t for i in range(first,first+n) for t in 'ABC'],
             'round order')
    return by_series


def check_two(rows,details):
    checked=[r for r in details if r['event']=='CHECKED']
    index={r['key']:r for r in checked}
    need(len(checked)==len(index)==867,'S2 count')
    for k in range(1,9):
        for r in rows['S2',k]:
            book=index[r['id']]
            need(book['powered']==r['reported_coverage'] and book['passed']==r['reported_numeric_pass'],
                 'S2 decision')
            base=book['results']['base']
            need(len(r['metrics'])==len(r['hits'])==4,'S2 dimensions')
            for value,reported in zip((base['annual_pct'],-base['drawdown_pct'],base['positive_pct']),
                                       r['metrics'][1:]):
                need(abs(value-reported)<1e-10,'S2 metric')
    group=rows['S2',8]
    print('S2',len(index),sum(b['powered'] for b in checked),sum(r['reported_coverage'] for r in group))
    print('S2 thresholds',[sum(r['hits'][j] for r in group) for j in range(4)])
    print('S2 best',[max((r['metrics'][j],r['id']) for r in group) for j in range(4)])
    for mode in ('base','b7','late','joint'):
        cases=[index[r['id']]['results'][mode] for r in group]
        need(all(c['first']+c['second']==c['cents'] for c in cases),'financial halves')
        print(mode,len(cases),min(c['first'] for c in cases),min(c['second'] for c in cases),
              sorted(set(c['carry'] for c in cases)))


def check_three(rows,trend,samples):
    checked=[r for r in trend if r['event']=='VERIFIED']
    need(len(checked)==len({r['key'] for r in checked})==536,'S3 count')
    print('S3',*[sum(r[k] for r in checked) for k in ('comparisons','sharpe_checks','cash_checks')],
          max(r['error'] for r in checked))
    group={r['id']:r for r in rows['S3',5]}
    failures={}
    for r in samples:
        if r['number']<230:
            continue
        need(r['event']=='VERIFIED' and set(r['values'])==set('ABC'),'bootstrap cases')
        for tag,item in r['values'].items():
            name=str(r['number'])+tag
            row=group[name]
            need(name not in failures and row['pin']==r['pin'],'S3 association')
            need(item['coverage']==row['reported_coverage'] and item['numeric']==row['reported_numeric_pass']
                 and (item['nonpositive']<5)==item['passed']==('K0_bootstrap' not in row['fails']),
                 'bootstrap decision')
            failures[name]=item['nonpositive']
    need(set(failures)==set(group) and set(group)<={r['key'] for r in checked},'S3 coverage')
    full=[r for r in group.values() if all(r['hits'])]
    equal=[r['id'] for r in full if r['reported_coverage'] and
           not set(r['fails'])&{'K0_equal_exposure_h1','K0_equal_exposure_h2'}]
    print('S3 thresholds',[sum(r['hits'][j] for r in group.values()) for j in range(4)],len(full))
    print('S3 equal',len(equal),sorted((failures[k],k) for k in equal))
    print('S3 nonpositive',min((v,k) for k,v in failures.items()),max(failures.values()))
    print('S3 capital',[r['id'] for r in group.values() if 'daily_capital' in r['fails']])


def verify():
    by_group=split(records('development_24'))
    check_two(by_group,records('reversal346_01','reversal337_01'))
    check_three(by_group,records('trend241_01','trend232_01'),records('resample241_01','resample232_01'))


if __name__=='__main__':
    verify()
