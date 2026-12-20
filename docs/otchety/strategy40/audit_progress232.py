"""Reconcile S2 through 337 and S3 through 232 with the previous independent checks."""
import json
from audit_stages229 import records as previous
from audit_trend import HERE, need, signed

PINS = {
    'development_23':'9a4b96ef00adb88e31926cc9fbb3f47d0ed326770a06cfd896dfcadf2319be6c',
    'trend232_01':'87cf7657b4e0f0894ed694fca2a922264812827c74bfb6c22039cc9098d3e496',
    'resample232_01':'0c2f460135ad8701bef32ca8b2877536605852cd8e02b6e45a8a483a4901522d',
    'reversal337_01':'360a6fd2bfb9e98e18fd29487ebae97a8b838cdf1c7d6d8b911d743d9f9d1b51',
    'cuts337_01':'b422922c30cd52bcb06e3a7408f06ca6250219b2d1ea0d6c4f7852c77f62b5c4',
}


def records(key,prior=None):
    rows = list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS',key)
    for row in rows:
        row.pop('utc',None)
    current=rows[1:-1]
    if prior:
        old=previous(prior)
        need(current[:len(old)]==old and len(current)>len(old),prior)
    return current


def screens(rows, keys):
    cases={'base','b7','late','joint','b12'}
    pairs={(r['key'],r['mode']):r for r in rows if r['event']=='DETAIL'}
    need(len(pairs)==600==sum(r['event']=='DETAIL' for r in rows)
         and set(pairs)=={(k,m) for k in keys for m in cases},'five complete scenarios')
    for field in ('raw','both','stock'):
        def positive(k,topic):
            values=[pairs[k,m][topic][field] for m in cases]
            need(all(len(v)==2 and all(type(x) is int for x in v) for v in values),'parts')
            return all(min(v)>0 for v in values)
        own=sorted(k for k in keys if positive(k,'own'))
        also=[k for k in own if positive(k,'delta')]
        cohort,=[r for r in rows if r['event']=='COHORT' and r['field']==field and set(r['modes'])==cases]
        need(own==cohort['passed'] and also==cohort['also_vs_control'],'cohort')
        yield field,own,also


def verify():
    by_group={(r['strategy'],r['series']):r['rows'] for r in records('development_23')}
    for row in previous('development_22'):
        prefix=row['rows']
        need(by_group[row['strategy'],row['series']][:len(prefix)]==prefix,'previous metrics')
    two=records('reversal337_01','reversal329_01')
    observations={r['key']:r for r in two if r['event']=='CHECKED'}
    group=by_group['S2',7]
    keys={r['id'] for r in group}
    need(len(keys)==len(group)==120 and len(observations)==840,'S2')
    print('S2 coverage',sum(r['powered'] for r in observations.values()),
          sum(observations[k]['powered'] for k in keys))
    for eligible in (False,True):
        pool=[r for r in group if not eligible or observations[r['id']]['powered']]
        print('S2 best',eligible,[max((r['metrics'][j],r['id']) for r in pool) for j in range(4)])
    good=[r for r in group if r['hits'][2]]
    print('drawdown',len(good),sum(observations[r['id']]['powered'] for r in good),
          sum(r['metrics'][1]<0 for r in good))
    for field,own,also in screens(records('cuts337_01'),keys):
        print(field,len(own),own if len(own)<10 else '',also)
    trend=records('trend232_01','trend229_01')
    checked=[r for r in trend if r['event']=='VERIFIED']
    need(len(checked)==len({r['key'] for r in checked})==509,'S3')
    print('S3',*[sum(r[k] for r in checked) for k in ('comparisons','sharpe_checks','cash_checks')],
          max(r['error'] for r in checked))
    three={r['id']:r for r in by_group['S3',5]}
    failures={}
    for row in records('resample232_01','resample229_01'):
        if row['number']>=230:
            for tag,item in row['values'].items():
                name=str(row['number'])+tag
                need(row['pin']==three[name]['pin'],'source association')
                failures[name]=item['nonpositive']
    need(set(failures)==set(three) and len(three)==9,'coverage')
    print('S3 thresholds',[sum(r['hits'][j] for r in three.values()) for j in range(4)],
          sum(all(r['hits']) for r in three.values()))
    print('S3 K0 equal R2',sum('K0_equal_exposure_h2' not in r['fails'] for r in three.values()),
          'nonpositive',min(failures.values()),max(failures.values()))


if __name__=='__main__':
    verify()
