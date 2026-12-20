"""Cross-check completed S2 and S3 series through rounds 417 and 309, using signed audit logs only."""
import json

from audit_progress289 import records as previous
from audit_stages189 import stages
from audit_trend import HERE, need, signed

PINS={
    'resample309_01':'555b9fc9fec89d803ac67a3c87fe39fd4262ad3c8bb97134420180177ebad920',
    'trend309_01':'32b26b99621492670272f088e46f35d5d8584e4ca6a2c04df5737c13ef51db4b',
    'reversal417_01':'fd0fb73bea72415e0db45ef9b6c6d781a6f68ff55266acb3b04a8ca035fbe6c6',
    'development_29':'e8a2a81dd793963195ba53a872d16dc33da36c5023a51a1f2498df4146b424dd',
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
    old=previous('development_28')
    need(len(by)==len(rows)==15 and len(old)==15,'unexpected series')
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
    need(len(checks)==len(data)==1080,'S2 size')
    for series in range(1,10):
        for v in table['S2',series]:
            row=data[v['id']]
            need(row['powered']==v['reported_coverage'] and row['passed']==v['reported_numeric_pass'],
                 'S2 association')
            base=row['results']['base']
            for k,m in zip(('annual_pct','drawdown_pct','positive_pct'),v['metrics'][1:]):
                need(abs(base[k]-(-m if k=='drawdown_pct' else m))<1e-10,'S2 value')
            for sc in row['results'].values():
                need(sc['first']+sc['second']==sc['cents'],'cash')
    last=table['S2',9]
    halves={m:sum(min(data[v['id']]['results'][m][part] for part in ('first','second'))>0
                  for v in last) for m in ['base','joint']}
    return dict(total=len(data),powered=sum(r['powered'] for r in checks),
                profits={m:[v['id'] for v in last if data[v['id']]['results'][m]['cents']>0] for m in ['base','joint']},
                positive_days=[(v['id'],v['metrics']) for v in last if v['hits'][-1]],
                recent=sum(v['reported_coverage'] for v in last),positive=halves,
                any_hit=[v['id'] for v in last if any(v['hits'])])


def trend(table,rows,samples):
    checks=[r for r in rows if r['event']=='VERIFIED']
    checks_by_key={r['key']:r for r in checks}
    need(len(checks_by_key)==len(checks)==740,'S3 size')
    group={r['id']:r for r in table['S3',6]}
    comparisons={(r['key'],r['control']):r for r in rows if r['event']=='CONTROL'}
    need(len(comparisons)==1480,'controls')
    counts,keep=stages({k:r['hits'] for k,r in group.items()},comparisons)
    samples_by_key={}
    for s in samples:
        if s['number']<270:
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
    frontier=[]
    for key,v in group.items():
        def dominates(other):
            return all(x>=y for x,y in zip(other['metrics'],v['metrics'])) and (
                samples_by_key[other['id']]<=samples_by_key[key] and
                (other['metrics']!=v['metrics'] or samples_by_key[other['id']]<samples_by_key[key]))
        if not any(dominates(o) for o in group.values()):
            frontier.append(key)
    leaders=[max(group,key=lambda k:group[k]['metrics'][j]) for j in range(4)]
    return dict(frontier=frontier,leaders=[(k,group[k]['metrics'],samples_by_key[k]) for k in leaders],
                totals=[sum(r[k] for r in checks) for k in ('comparisons','sharpe_checks','cash_checks')],
                error=max(r['error'] for r in checks),stages=counts,selected=selected,
                best=min(ranked),distinct=min((r for r in ranked if r[1] in selected),default=None),
                capital=[k for k,v in group.items() if 'daily_capital' in v['fails']])


def probabilities(by,checks,samples):
    """Recombine the two integer probability intervals and match them to the live receipts."""
    pins={279:'430f467eaef9e155bb3286500802623139c0f2dd00715d15e714d3b6aa20c27c',
          289:'238584c45691c76a8921e874874a090b624df1cf062aa18c59806aea01138b87',
          299:'90e704c829ff68b64d59e38ed786e3e0a1b6649033c4ed77ba62f3e7dc9a6934',
          309:'034ddb868d64296e0df3a9a517400ac97255e77860403662135a6cb6805c1224'}
    base=HERE/'S3/series06/checks10'
    snapshots={str(row['number'])+name:v['nonpositive'] for row in samples for name,v in row['values'].items()}
    delta={r['key']:r for r in checks if r['event']=='CONTROL' and r['control']=='K0'}
    sample={r['id']:r for r in by['S3',6]}
    results={}
    previous264={}
    for stop,pin in pins.items():
        doc=list(map(json.loads,signed(base/f'logTEN{stop}.jsonl',pin).splitlines()))
        need(doc[0]['event']=='START' and doc[-1]['event']=='COMPLETE','distribution')
        for r in doc:
            if r['event']!='DISTRIBUTION':
                continue
            k=r['name']
            a,b,j=r['h1'],r['h2'],r['joint']
            need(r['count']==snapshots[k] and (a['ways'],b['ways'])==(48**16,36**12),'count')
            for h in ('h1','h2'):
                z=r[h]
                need(0<=z['low']<=z['high']<=z['ways'] and
                     abs(z['total']-delta[k][h]['main'])<1e-10,'mass and money')
                need(z['omit2']<=z['omit1']<=z['total'] or z['positive']<2,'best months')
            w=a['ways']*b['ways']
            need(w==j['ways'] and all(j[t]==a[t]*b['ways']+b[t]*a['ways']-a[t]*b[t]
                                     for t in ('low','high')),'joint')
            if k.startswith('264'):
                need(previous264.setdefault(k,j)==j,'264 stability')
                continue
            need(k not in results and k in sample and sample[k]['pin']==doc[0]['files']['../out'+k[:-1]+'.json'],
                 'distribution identity')
            results[k]=r
    need(set(sample)==set(results),'all distributions')
    sensitivity=[]
    for stop in pins:
        part=[v for k,v in results.items() if stop-10<int(k[:-1])<=stop]
        need(len(part)==30,'incomplete ten')
        line={'last':stop, 'min_fail':min(r['count'] for r in part)}
        for halves in [('h1',),('h2',),('h1','h2')]:
            line['+'.join(halves)]=[sum(min(r[h][m] for h in halves)>0 for r in part)
                                     for m in ['total','omit1','omit2']]
        sensitivity.append(line)
    return dict(sensitivity=sensitivity,
                positive_after_one=[k for k,r in results.items() if min(r[h]['omit1'] for h in ('h1','h2'))>0],
                positive_after_two=[k for k,r in results.items() if min(r[h]['omit2'] for h in ('h1','h2'))>0],
                floors=[min((r['joint'][t]/r['joint']['ways'],k) for k,r in results.items())
                        for t in ('low','high')],
                r2_after_one=sum(r['h2']['omit1']>0 for k,r in results.items() if int(k[:-1])>=280),
                rarest=min((r['count'],k) for k,r in results.items()))


def verify():
    by=split(records('development_29'))
    samples=records('resample309_01','resample289_01')
    checks=records('trend309_01','trend289_01')
    return dict(s2=reversal(by,records('reversal417_01','reversal397_01')),
                s3=trend(by,checks,samples),risk=probabilities(by,checks,samples))


if __name__=='__main__':
    print(verify())
