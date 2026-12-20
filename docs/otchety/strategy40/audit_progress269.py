"""Cross-check eight S2 series and five S3 series, using signed audit logs only."""
import json

from audit_progress264 import records as previous
from audit_stages189 import stages
from audit_trend import HERE, need, signed

PINS={
    'resample269_01':'4c5d61d5456ed64d7523b5b9c6a3ee7414021e7781c90a2a8d4a8838822db98b',
    'trend269_01':'8ea4ba17bd509190d219bf9a5e41317fea22337e3b1c344f1e830cb237812c00',
    'reversal377_01':'13da995ee50ece2b2c4b1abe5b91bd9128a7c08bddbeb10a63135a8e6997ac30',
    'development_27':'288eacf534fc8bcb799d23b84bbf7e1483eb6e772673d4d099d6ff60808a9b6e',
}


def records(key,prior=None):
    rows=list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS'
         and not any(r.get('calls') for r in rows),key)
    for r in rows:
        r.pop('utc',None)
    current=rows[1:-1]
    if prior:
        old=previous(prior)
        need(current[:len(old)]==old and len(current)>len(old),prior)
    return current


def split(rows):
    by={(r['strategy'],r['series']):r['rows'] for r in rows}
    old=previous('development_26')
    need(len(by)==len(rows)==len(old)==13,'unexpected series')
    for r in old:
        key=r['strategy'],r['series']
        group=by[key]
        start=(58 if key[0]=='S2' else 70)+40*(key[1]-1)
        need(group[:len(r['rows'])]==r['rows'],'drift')
        need([row['id'] for row in group]==[str(i)+k for i in range(start,start+40) for k in 'ABC'],'order')
        need(not any(row['reported_numeric_pass'] for row in group),'reassess positive record')
    return by


def reversal(table,rows):
    checks=[r for r in rows if r['event']=='CHECKED']
    data={r['key']:r for r in checks}
    need(len(checks)==len(data)==960,'S2 size')
    for series in range(1,9):
        for v in table['S2',series]:
            row=data[v['id']]
            need(row['powered']==v['reported_coverage'] and row['passed']==v['reported_numeric_pass'],
                 'S2 association')
            base=row['results']['base']
            for k,m in zip(('annual_pct','drawdown_pct','positive_pct'),v['metrics'][1:]):
                need(abs(base[k]-(-m if k=='drawdown_pct' else m))<1e-10,'S2 value')
            for sc in row['results'].values():
                need(sc['first']+sc['second']==sc['cents'],'cash')
    last=table['S2',8]
    halves={m:sum(min(data[v['id']]['results'][m][part] for part in ('first','second'))>0
                  for v in last) for m in ['base','joint']}
    return dict(total=len(data),powered=sum(r['powered'] for r in checks),
                recent=sum(v['reported_coverage'] for v in last),positive=halves,
                any_hit=[v['id'] for v in last if any(v['hits'])])


def trend(table,rows,samples):
    checks=[r for r in rows if r['event']=='VERIFIED']
    checks_by_key={r['key']:r for r in checks}
    need(len(checks_by_key)==len(checks)==620,'S3 size')
    group={r['id']:r for r in table['S3',5]}
    comparisons={(r['key'],r['control']):r for r in rows if r['event']=='CONTROL'}
    need(len(comparisons)==1240,'controls')
    counts,keep=stages({k:r['hits'] for k,r in group.items()},comparisons)
    samples_by_key={}
    for s in samples:
        if s['number']<230:
            continue
        need(s['event']=='VERIFIED' and set(s['values'])==set('ABC'),'samples')
        for k,r in s['values'].items():
            key=str(s['number'])+k
            v=group[key]
            need(key not in samples_by_key and s['pin']==v['pin'] and r['coverage']==v['reported_coverage']
                 and r['numeric']==v['reported_numeric_pass'],'S3 association')
            need((r['nonpositive']<5)==r['passed']==('K0_bootstrap' not in v['fails']),'bootstrap')
            need(('U6' in v['fails'])==(checks_by_key[key]['duplicates']>0),'similarity')
            samples_by_key[key]=r['nonpositive']
    need(set(samples_by_key)==set(group),'tested IDs')
    omit=[k for k in keep if not {'K0_omit_year','K0_omit_ticker'}.intersection(group[k]['fails'])]
    selected=[k for k in omit if 'U6' not in group[k]['fails']]
    counts.extend([len(omit),len(selected),sum(samples_by_key[k]<5 for k in selected)])
    ranked=sorted((samples_by_key[k],k) for k,v in group.items() if all(v['hits']))
    return dict(totals=[sum(r[k] for r in checks) for k in ('comparisons','sharpe_checks','cash_checks')],
                error=max(r['error'] for r in checks),stages=counts,selected=selected,
                best=min(ranked),distinct=min((r for r in ranked if r[1] in selected),default=None),
                capital=[k for k,v in group.items() if 'daily_capital' in v['fails']])


def verify():
    by=split(records('development_27'))
    samples=records('resample269_01','resample264_01')
    return dict(s2=reversal(by,records('reversal377_01','reversal370_01')),
                s3=trend(by,records('trend269_01','trend264_01'),samples))


if __name__=='__main__':
    print(verify())
