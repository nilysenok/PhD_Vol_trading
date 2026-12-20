"""Interim cumulative figures from pinned S2/S3 receipts, excluding subsequent rounds."""
import json
from audit_progress217 import receipt as old
from audit_stages189 import stages
from audit_trend import HERE, need, signed


PINS = {
    'half221_221_01':'ed19425b905745981caec8399f245aa6dddda06e851d1be9dd83d2b2cbdd551a',
    'half222_224_01':'148a8b4906111ca6a000a6b34e8865bfd88dcb5dea519d0fa79e1ae4b2a288a6',
    'half225_225_01':'53baafe6d1a2317b5add47c13a14c502b1f9c186154e5def4c8cd1096a679b85',
    'development_21':'23ed4a36c1d0d4a16005aaacc59ce8f9d275f5ec0e651a171dda8d676ad73748',
    'reversal325_01':'97f3d74f0f98185ba9ad26b6a158eecdee31662b796f1697dd30a286dcbfb72e',
    'trend225_01':'23a323db7f80767b3e201978b48bec5a112288dfa6549c146042ba18a962dd75',
    'resample225_01':'681254a13f61cec21aa9fb2dd4d2d13d855bf48c8d731caea3dc4b968e8b9177',
}


def records(key,prior=None):
    rows=list(map(json.loads,signed(HERE/(key+'.jsonl'),PINS[key]).splitlines()))
    need(rows[0]['event']=='START' and rows[-1]['event']=='PASS','unverified '+key)
    for row in rows:
        row.pop('utc',None)
    rows=rows[1:-1]
    if prior:
        prefix=old(prior)
        need(rows[:len(prefix)]==prefix and len(rows)>len(prefix),'prior '+key)
    return rows



def fractional():
    details={}
    for key in ('half221_221_01','half222_224_01','half225_225_01'):
        for entry in records(key):
            if entry['event']=='VERIFIED':
                k=(str(entry['n'])+entry['tag'],entry['mode'])
                need(k not in details,'duplicate tape')
                details[k]=entry['parts']
    need(len(details)==75,'fractional books')
    for mode in ('main','entry','exit','both'):
        cases=[(key,x,y) for (key,s),(x,y) in details.items() if s==mode and key[-1] in 'ABC']
        need(len(cases)==15,'size variants')
        for key,x,y in cases:
            for r in (x,y):
                gap=r['buy_half']+r['sell_half']-r['add']-r['cut']
                need(gap==r['full_halves']-r['billed_halves'] and
                     abs(r['net']-r['half_only']-r['mixed']-gap/120)<1e-9,'size effect')
        for field in ('net','gross'):
            print(mode,field,[(key,round(x[field],5),round(y[field],5))
                              for key,x,y in cases if max(x[field],y[field])>=0])
        if mode=='main':
            for key,x,y in cases:
                print(key,*[round(x[k]+y[k],6) for k in ('buy_half','sell_half','cut','add','saved')],
                      round(x['net'],5),round(y['net'],5))
    return details


def verify():
    by_group={(v['strategy'],v['series']):v['rows'] for v in records('development_21')}
    for row in old('development_20'):
        checked=row['rows']
        need(by_group[row['strategy'],row['series']][:len(checked)]==checked,'prior metrics')
    for family,key,count in [('S2',7,84),('S3',4,108)]:
        rows=by_group[family,key]
        need(len(rows)==count,'three per round')
        print(family,count,[sum(r['hits'][j] for r in rows) for j in range(4)],
              sum(all(r['hits']) for r in rows))
    data=records('reversal325_01','reversal313_01')
    s2={r['key']:r for r in data if r['event']=='CHECKED'}
    need(len(s2)==804,'S2 size')
    group=by_group['S2',7]
    print('S2 sufficient',sum(v['powered'] for v in s2.values()),
          sum(s2[r['id']]['powered'] for r in group))
    print('S2 best',*[max((r['metrics'][i],r['id']) for r in group) for i in range(4)])
    print('S2 any target',[r['id'] for r in group if any(r['hits'])])
    trend=records('trend225_01','trend217_01')
    sampling=records('resample225_01','resample217_01')
    checked={r['key']:r for r in trend if r['event']=='VERIFIED'}
    need(len(checked)==488,'S3 size')
    print('S3',len(checked),*[sum(r[k] for r in checked.values())
                            for k in ('comparisons','sharpe_checks','cash_checks')],
          max(r['error'] for r in checked.values()))
    current={r['id']:r for r in by_group['S3',4]}
    paired={(r['key'],r['control']):r for r in trend if r['event']=='CONTROL'}
    counts,keys=stages({k:r['hits'] for k,r in current.items()},paired)
    keep=[k for k in keys if not set(current[k]['fails']) & {'K0_omit_year','K0_omit_ticker'}]
    unique=[k for k in keep if checked[k]['duplicates']==0]
    values={}
    for row in sampling:
        if row['number']>=190:
            for tag,item in row['values'].items():
                name=str(row['number'])+tag
                need(row['pin']==current[name]['pin'],'source association')
                values[name]=item['nonpositive']
    need(set(values)==set(current),'resampling')
    passed=[(value,k) for k,value in values.items() if all(current[k]['hits'])]
    counts.extend([len(keep),len(unique),sum(values[k]<=4 for k in unique)])
    print('S3 screens',counts,min(passed),max(passed))
    print('S3 additional',sorted(set(unique)-set(old('stages209_01')[0]['selected'])))
    print('218-225',min((v,k) for k,v in values.items() if int(k[:-1])>=218))
    fractional()
    return counts


if __name__=='__main__':
    verify()
