"""Audit only signed counts in S5-05 and S6-04/05, without dividend or price histories."""
import json

from audit_c131 import HERE, demand, lines, read

S5=HERE/'S5/report05'
PAIR04='18c46871c15e89ce6b9925fcf37131b55cfc5ba8c5d7946fc553b1d25065ae84'
PAIR05='b05192fe4bc2bd73aa557dd4ed2f5e7d5c583273d2ed2c19b6de552652cbb0a4'
PUBLIC='1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104'
PAYMENTS='04c52127c79bf58dfbd1a3e528e900c53433557ce38cc3acfde44b4facd9cb5f'
MISSES='after_last before_first missing_own_day outside_universe'.split()


def counts(data):
    keys=['payouts','yields','missing_prices']
    demand(all(type(data[k]) is int and data[k]>=0 for k in keys),'counts')
    demand(set(data['reason_counts'])==set(MISSES) and all(type(n) is int and n==0 for n in
           data['reason_counts'].values()),'unmatched dates')
    demand(data['payouts']==data['yields'] and data['missing_prices']==0,'missing dates')
    return data['yields']


def paired(path,pin):
    events=lines(read(HERE/'S6'/path,pin))
    demand(events[-1]['event']=='PASS' and events[5]['event']=='COUNTS','unverified pair')
    recorded=events[5]['units']
    demand(recorded['missing_indices']=={k:[] for k in MISSES},'unmatched indices')
    return counts(recorded)


def released():
    start,stop=lines(read(S5/'published505_R_01.jsonl',PUBLIC))
    meta=stop['files']['dividends']
    demand(start['event']=='START' and stop['event']=='SUCCESS' and meta['sha']==PAYMENTS,'release')
    raw=read(S5/'published505_R_01/dividends.jsonl',PAYMENTS)
    header,(values,)=map(json.loads,raw.splitlines())
    demand(meta['bytes']==len(raw) and header['rows']==meta['rows']==1 and
           header['columns']==['payouts','yields','missing',*MISSES] and len(values)==7,'layout')
    return counts(dict(payouts=values[0],yields=values[1],missing_prices=values[2],
                       reason_counts=dict(zip(MISSES,values[3:]))))


def verify():
    results={'S5-05':released(),'S6-04':paired('rotation/pair_s604_01.jsonl',PAIR04),
             'S6-05':paired('conflict/pair_s605_01.jsonl',PAIR05)}
    demand(set(results.values())=={172},'record counts')
    return results


if __name__=='__main__':
    print(verify())
