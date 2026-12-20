"""Reproduce the 313 / 217 development summary using signed receipts only."""
import json

from audit_stages189 import stages
from audit_stages209 import PINS as FIRST
from audit_trend import HERE, need, signed

PINS = {
    **FIRST,
    'reversal307_01':'6f3f984764f02096346cae4fb5a8973f81c5132e9a08988f853e9fa69f4a94f1',
    'stages209_01':'13a4cfeceb2c8cad3b2bd92dc0ee93c2e0324d09dee318b22b01599cd9687489',
    'development_20':'7f9a852295b3a651674577f09740a65b41cc0fa209a61bbb638a7ee5635515dc',
    'trend217_01':'c063df5cb90336ec380b8076521d8c935928c746e9d350ec9dd8344545a237be',
    'resample217_01':'ce8c006a7335cd8cb24542bf411126fbdb3bfdcf63507bda72fa37705b3b62ce',
    'reversal313_01':'1bacfb58b4366ec75f31110a7a47c7d2a0f7d17115e61033fae92b4042d26d4d'}


def receipt(key):
    data=list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(data[0]['event']=='START' and data[-1]['event']=='PASS',key)
    for item in data:
        item.pop('utc',None)
    return data[1:-1]


def extended(before,after):
    a,b=receipt(before),receipt(after)
    need(a==b[:len(a)] and len(b)>len(a),'prior '+before)
    print(after,len(a),len(b))
    return b


def check():
    panels={(x['strategy'],x['series']):x['rows'] for x in receipt('development_20')}
    for old in receipt('development_19'):
        rows=old['rows']
        need(rows==panels[old['strategy'],old['series']][:len(rows)],'development prefix')
    prior=extended('reversal307_01','reversal313_01')
    s2={r['key']:r for r in prior if r['event']=='CHECKED'}
    need(len(s2)==768 and sum(r['powered'] for r in s2.values())==665,'S2 coverage')
    recent=panels['S2',7]
    need([r['id'] for r in recent if any(r['hits'])]==['304C','309C'],'S2 goals')
    print('S2',min((s2[r['id']]['raw'],r['id']) for r in recent))
    for j in range(4):
        print(j,max((r['metrics'][j],r['id']) for r in recent))

    trend=extended('trend209_01','trend217_01')
    resampling=extended('resample209_01','resample217_01')
    checked={r['key']:r for r in trend if r['event']=='VERIFIED'}
    print('S3',len(checked),*[sum(r[k] for r in checked.values())
                            for k in ('comparisons','sharpe_checks','cash_checks')],
          max(r['error'] for r in checked.values()))
    current={r['id']:r for r in panels['S3',4]}
    paired={(r['key'],r['control']):r for r in trend if r['event']=='CONTROL'}
    counts,keys=stages({k:r['hits'] for k,r in current.items()},paired)
    keep=[k for k in keys if not set(current[k]['fails'])&{'K0_omit_year','K0_omit_ticker'}]
    counts.append(len(keep))
    unique=[k for k in keep if checked[k]['duplicates']==0]
    counts.append(len(unique))
    need(set(unique)==set(receipt('stages209_01')[0]['selected']),'changed selection')
    vals={}
    for row in resampling:
        if row['number']>=190:
            for k,v in row['values'].items():
                name=str(row['number'])+k
                need(row['pin']==current[name]['pin'],'source association')
                vals[name]=v['nonpositive']
    need(set(vals)==set(current) and len(vals)==84,'resampling')
    passed=[(n,k) for k,n in vals.items() if all(current[k]['hits'])]
    counts.append(sum(vals[k]<=4 for k in unique))
    need(counts==[79,61,56,34,34,34,33,13,0],'cumulative filters')
    print('After checks',counts,min(passed),max(passed))
    print('210-217',min((n,k) for k,n in vals.items() if int(k[:-1])>=210),
          [(k,checked[k]['duplicates']) for k in keys if int(k[:-1])>=210])


if __name__=='__main__':
    check()
