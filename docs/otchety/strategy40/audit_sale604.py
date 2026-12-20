"""Audit S6-04 in published units, without reading any individual trades."""
import csv
from collections import defaultdict
from decimal import Decimal as D
from io import StringIO

from audit_c131 import demand, lines, read
from audit_s604_pair import STUDY

SUMMARY='dd2ff607975e9c1eaad08bf872c14c6d9282228b2a36f5afc15bf8c9e4ba86b7'
PLAN='29e930b5cea3d5b2a9a8659677787389b8025d1f4c079364c566312f7ccd0983'
PAIR='19e7f8145370dac0762a728e8159cef3521642e1e5caf85b92e0d1a66e7de946'
SESSIONS=('DAY','NIGHT')
PARTS=('R1','R2')


def tables():
    start,end=lines(read(STUDY/'summary01.jsonl',SUMMARY))
    demand(start['event']=='START' and end['event']=='SUCCESS' and start['plan']==PLAN
           and start['pair']==PAIR and start['calls']==end['calls']==0,'receipts')
    pins=end['files']
    folder=STUDY/'tables'
    demand(len(pins)==29 and {p.name for p in folder.iterdir()}=={k+'.csv' for k in pins},'inventory')
    results={}
    for k,item in pins.items():
        raw=read(folder/(k+'.csv'),item['sha'])
        records=list(csv.DictReader(StringIO(raw.decode())))
        demand(len(records)==item['rows'] and all(None not in row for row in records),'row count')
        if k in ('priority','acceleration','days','pairs'):
            results[k]=records
    return results


def equal(left,right):
    demand(abs(left-right)<=D('2e-12'),'cash identity')


def amount(row,suffix=''):
    return sum(D(row[k+suffix]) for k in ('hold','delay','dividends'))-D(row['commission'+suffix])


def threshold(evening,passive,combined,changed):
    demand(changed>0,'no earlier sales')
    factor=D(10000)/changed
    return ((evening-passive)*factor,(combined-passive)*factor,(evening-combined)*factor)


def analysis(data):
    net=defaultdict(D)
    buys=defaultdict(int)
    for r in data['priority']:
        key=r['path'],r['session']
        demand(r['part'] in PARTS and key[1] in SESSIONS and
               int(r['over6'])==int(r['unclosed'])==0,'coverage')
        net[key]+=amount(r)
        buys[key]+=int(r['filled'])
    totals={}
    for r in data['days']:
        if r['field']=='all' and r['key']=='R':
            k=r['p']
            demand(k not in totals,'duplicate totals')
            totals[k]=D(r['net'])
            equal(totals[k],sum(net[k,x] for x in SESSIONS))
            equal(D(r['buy']),sum(buys[k,x] for x in SESSIONS))
    demand(len(totals)==19,'path count')
    keys=set()
    early=defaultdict(int)
    effect=defaultdict(D)
    for r in data['acceleration']:
        key=r['a'],r['b']
        label=(key,r['part'],r['status'])
        demand(label not in keys,'duplicate acceleration')
        keys.add(label)
        gain=amount(r)-amount(r,'_passive')
        if r['status']=='earlier':
            demand(int(r['triggered'])==int(r['n'])>0 and r['observed']=='True','earlier')
            early[key]+=int(r['n'])
        else:
            demand(r['status']=='no_signal' and int(r['triggered'])==0,'inactive')
            equal(gain,0)
        effect[key]+=gain
    sides=[(p+k,p+'H'+k) for k in 'ABC' for p in ('','E_')]
    demand(keys=={(k,t,s) for k in sides for t in PARTS for s in ('earlier','no_signal')},'six pairs')
    for a,h in sides:
        equal(effect[a,h],totals[a]-totals[h])
        equal(net[a,'NIGHT'],net[h,'NIGHT'])
        demand(all(buys[a,x]==buys[h,x] for x in SESSIONS),'same entry counts')
    result={}
    for k in 'ABC':
        a,h='E_'+k,'E_H'+k
        day=net[a,'DAY']-totals[k]
        evening=net[a,'NIGHT']-totals['REF']
        difference=totals[a]-totals['REF']
        equal(totals[k]+day+evening,difference)
        rows=[r for r in data['pairs'] if (r['a'],r['b'])==(a,'REF')]
        demand(sorted(r['part'] for r in rows)==sorted(PARTS),'two parts')
        equal(sum(D(r['delta_net']) for r in rows),difference*100/17)
        count=early[a,h]
        required,observed,gap=threshold(totals['REF'],totals[h],totals[a],count)
        equal(required-observed,gap)
        result[a]=dict(changed=count,required=required,observed=observed,gap=gap,
                       day=totals[k]*100/17,selection=day*100/17,
                       evening=evening*100/17,total=difference*100/17)
    return result


if __name__=='__main__':
    for name,row in analysis(tables()).items():
        print(name,*(f'{k}={v:.4f}' for k,v in row.items()))
