"""Join the signed S2/S3 progress snapshots to independent execution and resampling checks."""
import json

from audit_progress252 import records as previous
from audit_trend import HERE, need, signed

PINS={
    'resample264_01':'f593026a09561353da01f9bd02cc7848e8475628cdf41941055d8df69fb92cff',
    'trend264_01':'23ec6b0d0cba5a4378b798ec08c08f4f27dd25a132d809491e2aa78985b33da2',
    'reversal370_01':'afb69c5a1a7a9a91880105d037c81372d705401c4325fda9a71a42bcd0e83a11',
    'development_26':'9b0dec6d6abe73f082509e3b5d13f0fb6f1e4bb9241f38770ec9fd31180aca5d',
    'S3/series05/logRISK264':'d2a7c5ec5a8bd8c8aa03b38e37bb146a39593489199f820c1d331837ed46621f'
}


def records(key,prior=None):
    rows=list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']==('COMPLETE' if key.startswith('S3/') else 'PASS')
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
    old=previous('development_25')
    need(len(by)==len(rows)==len(old)==13,'unexpected series')
    for r in old:
        key=r['strategy'],r['series']
        group=by[key]
        start=(58 if key[0]=='S2' else 70)+40*(key[1]-1)
        n={('S2',8):33,('S3',5):35}.get(key,40)
        need(group[:len(r['rows'])]==r['rows'],'drift')
        need([row['id'] for row in group]==[str(i)+k for i in range(start,start+n) for k in 'ABC'],'order')
    return by


def reversal(table,rows):
    checked=[r for r in rows if r['event']=='CHECKED']
    data={r['key']:r for r in checked}
    need(len(checked)==len(data)==939,'S2 size')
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
    return dict(total=len(data),powered=sum(r['powered'] for r in checked),
                recent=sum(v['reported_coverage'] for v in last),positive=halves,
                any_hit=[v['id'] for v in last if any(v['hits'])])


def trend(table,rows,samples):
    checks=[r for r in rows if r['event']=='VERIFIED']
    keys={r['key'] for r in checks}
    need(len(keys)==len(checks)==605,'S3 size')
    series={v['id']:v for v in table['S3',5]}
    failures={}
    for s in samples:
        if s['number']<230:
            continue
        need(s['event']=='VERIFIED' and set(s['values'])==set('ABC'),'samples')
        for k,r in s['values'].items():
            key=str(s['number'])+k
            v=series[key]
            need(key not in failures and s['pin']==v['pin'] and r['coverage']==v['reported_coverage']
                 and r['numeric']==v['reported_numeric_pass'],'S3 association')
            need((r['nonpositive']<5)==r['passed']==('K0_bootstrap' not in v['fails']),'bootstrap')
            failures[key]=r['nonpositive']
    need(set(failures)==set(series)<=keys,'tested IDs')
    numeric=[v for v in series.values() if all(v['hits']) and v['reported_coverage']]
    result={}
    for name,tests in [('levels',[]),('equal',['K0_equal_exposure_h1','K0_equal_exposure_h2']),
                       ('omit',['K0_omit_year','K0_omit_ticker']),('distinct',['U6'])]:
        numeric=[v for v in numeric if not set(v['fails']).intersection(tests)]
        result[name]=[len(numeric),min(((failures[v['id']],v['id']) for v in numeric),default=None)]
    return dict(totals=[sum(r[k] for r in checks) for k in ('comparisons','sharpe_checks','cash_checks')],
                error=max(r['error'] for r in checks),stages=result,
                capital=[k for k,v in series.items() if 'daily_capital' in v['fails']])


def risk(rows,sample):
    def select(event):
        return [r for r in rows if r['event']==event]
    counts,=select('COUNTS')
    total,early,late,overlap,failed=counts['counts']
    need(total==10000 and early+late-overlap==failed==sample['values']['C']['nonpositive']
         and sample['number']==264,'resample totals')
    blocks=select('BLOCK')
    need(len(blocks)==84,'block starts')
    for year,n,hits in [(2015,48,early),(2019,36,late)]:
        months={f'{year+i//12:04d}-{1+i%12:02d}' for i in range(n)}
        group=[v for v in blocks if v['begin'] in months]
        need({v['begin'] for v in group}==months,'coverage')
        for field,size in [('hits',total),('failed_hits',failed),('part_hits',hits)]:
            need(sum(v[field] for v in group)==size*(n//3),'block totals')
    changes={}
    for ref in ('K0','H'):
        full,=[v for v in select('EQUAL') if v['ref']==ref]
        values=[v for v in select('MONTH') if v['ref']==ref]
        need(len(values)==36 and {v['date'] for v in values}==months,'month set')
        for field,dest in [('raw','raw'),('fixed','effect')]:
            need(abs(sum(v[field] for v in values)-full[dest])<1e-10,'monthly decomposition')
        need(full['effect']<0 and all(abs(v['without']+v['fixed']-full['effect'])<1e-10
                                        for v in values),'fixed effect')
        changes[ref]={v['date'] for v in values if v['rescaled']>0}
    return [len(changes['K0']),len(changes['H']),len(changes['H']&changes['K0'])]


def verify():
    by=split(records('development_26'))
    samples=records('resample264_01','resample252_01')
    return dict(s2=reversal(by,records('reversal370_01','reversal359_01')),
                s3=trend(by,records('trend264_01','trend252_01'),samples),
                month_264=risk(records('S3/series05/logRISK264'),samples[-1]))


if __name__=='__main__':
    print(verify())
