"""Reconcile printed counts and the 15 common-month tests with pinned audit logs."""
import json

from audit_progress225 import HERE, PINS, fractional, need, old, signed


def check():
    start,*summary,end=map(json.loads,signed(HERE/'stages225_01.jsonl',
        '10f46cf94c00d5f22637af65475090739be4c54e86a7f9c7766a19f9be24e2dd').splitlines())
    need(start['event']=='START' and end['event']=='PASS' and start['sources']==PINS,'stage logs')
    for key,pin in start['code'].items():
        signed(HERE/key,pin)
    for row in summary:
        row.pop('utc')
    earlier=old('stages209_01')
    need(summary[1:len(earlier)]==earlier[1:],'prior stages')
    need(summary[0]['selected']==[x['key'] for x in summary[1:]],'month coverage')
    stable=[r['key'] for r in summary[1:] if min(r['prior_months_removed'])>0]
    print('After excluding months',stable)
    details=fractional()
    printed={}
    for row in (HERE/'S3_HALF225.md').read_text().splitlines():
        if row.startswith('| 22'):
            key,*fields=[v.strip() for v in row.split('|')[1:-1]]
            need(key not in printed,'repeated label')
            printed[key]=[float(v.replace('−','-').replace(',','.')) for v in fields]
    need(len(printed)==15,'printed table size')
    for key,values in printed.items():
        x,y=details[key,'main']
        expected=[x[k]+y[k] for k in ('buy_half','sell_half','cut','add','saved')]
        expected.extend([x['net'],y['net']])
        need(values==[round(value,3) for value in expected],key+' table')
    print('Checked',len(printed)*7,'printed numbers')


if __name__=='__main__':
    check()
