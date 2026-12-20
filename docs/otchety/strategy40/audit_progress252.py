"""Cross-check the S2 and S3 signed summaries and bound the S3-251 diagnostic anomaly."""
import json
from audit_progress241 import records as previous
from audit_trend import HERE, need, signed

PINS={
    'resample252_01': '2669e1185f9cad21c75f5aaa27fe8bfcab61d0feb9129e50723cdd5f4dc42f8c',
    'trend252_01': 'b0caf1cd7a48cda5e01a8e4146ed600f26204505f6f556369dc72d5870110efb',
    'reversal359_01': '80f41b78c1e7fdc0f4f2a83d9cd2f247cc240214750eaefcd34857dc54cb845f',
    'development_25': '31d19f5accb74707f3c93d2ffb62d9c86be3794b5c2be7bebd29e8a426e93667',
    'S3/series05/logAXIS251': 'eb1c147c755810d677e9d98df5a703e0c5aa70dfa5dbe18857ca1ef5adb16855'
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
    old=previous('development_24')
    need(len(by)==len(rows)==len(old)==13,'unexpected series')
    for r in old:
        key=r['strategy'],r['series']
        group=by[key]
        start=(58 if key[0]=='S2' else 70)+40*(key[1]-1)
        n={('S2',8):22,('S3',5):23}.get(key,40)
        need(group[:len(r['rows'])]==r['rows'],'drift')
        need([row['id'] for row in group]==[str(i)+k for i in range(start,start+n) for k in 'ABC'],'order')
    return by


def axis(rows):
    actual=[r for r in rows if r['event']=='ACTUAL']
    diagnostic=[r for r in rows if r['event']=='DIAGNOSTIC']
    need(len(actual)==len({(r['key'],r['case']) for r in actual})==27,'books')
    need(len(diagnostic)==3 and {r['key'] for r in diagnostic}==set('ABC'),'diagnostics')
    need(sum(r['case']=='main' for r in actual)==12,'main books')
    for r in actual:
        h=r['held']
        need(h['peak']<=3 and not h['exceeds'] and max(h['hourly'])<=3 and
             abs(sum(h['hourly'])/27-h['axis'])<1e-12,'capacity')
        delayed=r['key'] in 'ABC' and r['case'] in ('exit','both')
        diff=r['different']
        need(len(diff)==int(delayed),'exception coverage')
        if delayed:
            need(diff[0]['date']=='2015-11-18' and abs(diff[0]['gap']+7/216)<1e-12,'delay gap')
    for r in diagnostic:
        need(abs(r['individual']-217/216)<1e-12 and r['observed']['hourly']==[3]*9,'denominator')
        need(r['carried']['hourly']==[3,4]+[3]*7 and r['carried']['exceeds']==['2015-11-18 11'],
             'carry across missing hour')
        at=[x for x in rows if x['event']=='HOUR' and x['time']=='2015-11-18 11' and x['key']==r['key']]
        need(len(at)==1 and at[0]['missing']==['LSRG'] and 'LSRG' not in at[0]['held'] and
             set(at[0]['last'])==set(at[0]['observed'])|{'LSRG'},'missing stock')


def two(group,rows):
    checks=[r for r in rows if r['event']=='CHECKED']
    lookup={r['key']:r for r in checks}
    need(len(lookup)==len(checks)==906,'S2 size')
    for r in (v for i in range(1,9) for v in group['S2',i]):
        result=lookup[r['id']]
        need(result['powered']==r['reported_coverage'] and result['passed']==r['reported_numeric_pass'],
             'coverage and decision')
        base=result['results']['base']
        for k,m in zip(('annual_pct','drawdown_pct','positive_pct'),r['metrics'][1:]):
            need(abs(base[k]-(-m if k=='drawdown_pct' else m))<1e-10,'S2 value')
        for s in result['results'].values():
            need(s['first']+s['second']==s['cents'],'cash')
    last=group['S2',8]
    print('S2',len(checks),sum(r['powered'] for r in checks),sum(r['reported_coverage'] for r in last))
    print('S2 thresholds',[sum(r['hits'][j] for r in last) for j in range(4)],
          [r['id'] for r in last if any(r['hits'])])
    for m in ['base','joint']:
        cases=[lookup[r['id']]['results'][m] for r in last]
        print(m,sum(min(c['first'],c['second'])>0 for c in cases))


def three(group,trend,samples):
    rows=[r for r in trend if r['event']=='VERIFIED']
    need(len(rows)==len({x['key'] for x in rows})==569,'S3 size')
    print('S3',*[sum(r[k] for r in rows) for k in ('comparisons','sharpe_checks','cash_checks')],
          max(r['error'] for r in rows))
    latest={r['id']:r for r in group['S3',5]}
    tests={}
    for r in samples:
        if r['number']<230:
            continue
        need(r['event']=='VERIFIED' and set(r['values'])==set('ABC'),'variants')
        for a,b in r['values'].items():
            key=str(r['number'])+a
            row=latest[key]
            need(key not in tests and row['pin']==r['pin'] and b['coverage']==row['reported_coverage']
                 and b['numeric']==row['reported_numeric_pass'],'S3 association')
            need((b['nonpositive']<5)==b['passed']==('K0_bootstrap' not in row['fails']),'bootstrap')
            tests[key]=b['nonpositive']
    need(set(tests)==set(latest)<={r['key'] for r in rows},'coverage')
    ok=[v for v in latest.values() if all(v['hits'])]
    equal=[x['id'] for x in ok if x['reported_coverage'] and
           not set(x['fails'])&{'K0_equal_exposure_h1','K0_equal_exposure_h2'}]
    print('S3 thresholds',[sum(r['hits'][j] for r in latest.values()) for j in range(4)],len(ok))
    print('S3 equal',len(equal),min((tests[x],x) for x in equal))
    print('S3 nonpositive',min((v,k) for k,v in tests.items()))
    print('S3 capital',[k for k,r in latest.items() if 'daily_capital' in r['fails']])


def verify():
    by=split(records('development_25'))
    two(by,records('reversal359_01','reversal346_01'))
    three(by,records('trend252_01','trend241_01'),records('resample252_01','resample241_01'))
    axis(records('S3/series05/logAXIS251'))


if __name__=='__main__':
    verify()
