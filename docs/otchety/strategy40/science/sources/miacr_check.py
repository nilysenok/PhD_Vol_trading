"""Independent rates, coverage and exact-value collisions. No equity data."""
from collections import defaultdict
from datetime import date
from fractions import Fraction as Q
import itertools
import json
from xml.dom.minidom import parseString
from bank_shape import digest,write
from cbr_fx import HERE,ROOT,need,FIRST
from deposit_check import read
from ruonia_check import records,END,PIN

RECEIPT='c3cf5e924c73d02900d33fec34d086fac4c26f16c5409862a35f2dd7722875d0'
RU='195453c24f91b868334a79b68afe9c8e89b4682f487ba3181ff875980633864d'
FIELDS=['d1','d7','d30','d90','d180','d360']
CODES=[3,4,7,5,6,8]
PRINTED={'2018-12-29':(773,773,None),'2019-01-09':(758,750,777),'2019-01-10':(757,751,768)}


def table(raw,lo,hi):
    need(FIRST<=lo<=hi<=END and b'<!' not in raw and b'\x00' not in raw,'scope')
    result={}
    with parseString(raw) as doc:
        dataset,=doc.getElementsByTagNameNS('*','mkr_base')
        for node in dataset.getElementsByTagNameNS('*','MKR'):
            fields={}
            for item in node.childNodes:
                if item.nodeType!=item.ELEMENT_NODE:
                    continue
                need(item.localName not in fields and all(k.nodeType==k.TEXT_NODE
                     for k in item.childNodes),'scalar')
                fields[item.localName]=''.join(k.data for k in item.childNodes)
            d=date.fromisoformat(fields.pop('CDate').split('T')[0])
            k=Q(fields.pop('p1'))
            need(lo<=d<=hi and 1<=k<=16 and k.denominator==1 and (d,k) not in result,'key')
            need(set(fields)<=set(FIELDS),'tenor')
            result[d,int(k)]=tuple(Q(fields[t]) if t in fields else None for t in FIELDS)
    need(result,'empty')
    return result


def rates(data):
    return {d:tuple(data.get((d,k),[None])[0] for k in CODES)
            for d in sorted({d for d,k in data if k in CODES})}


def check_print(daily):
    for day,expected in PRINTED.items():
        obs=tuple(100*r if r is not None else None for r in daily[date.fromisoformat(day)][:3])
        need(obs==expected,'printed '+day)
    return 3*len(PRINTED)


def comparable(a,b):
    return (b-a).days<=4


def spread(r):
    return (r[2]-r[1])*100


def complete(r):
    return None not in r[1:3]


def coverage(rows):
    observed=[(d,r) for d,r in rows.items() if complete(r)]
    changes=[]
    last=None
    for d,r in rows.items():
        if complete(r) and last and comparable(last,d):
            changes.append((d,spread(r)-spread(rows[last])))
        last=d if complete(r) else None
    months=lambda pairs:len({(d.year,d.month) for d,_ in pairs})
    return dict(days=len(rows),d1=[sum(r[i] is not None for r in rows.values()) for i in range(6)],
                pair=len(observed),triple=sum(r[0] is not None for d,r in observed),
                months=months(observed),changes=len(changes),changed_months=months(changes),
                robust=sum(abs(x)>2 for _,x in changes),
                mismatch=[sum((r[i] is None)!=(r[i+3] is None) for r in rows.values()) for i in range(3)])


def pairs(rows,anchor=None):
    blocks=defaultdict(list)
    for d,r in rows.items():
        if None in r[:3] or (anchor is not None and d not in anchor):
            continue
        key=r[:2]+(() if anchor is None else (anchor[d][0],))
        blocks[key].append(d)
    cases=0
    events=[]
    for group in blocks.values():
        for d,e in itertools.combinations(group,2):
            cases+=1
            q=abs(spread(rows[e])-spread(rows[d]))
            if q>2:
                events.append((d,e,q))
    return dict(equal=cases,distinct=len(events),days=len({d for x,y,_ in events for d in (x,y)}),
                first=list(map(str,min(events))) if events else None)


def measure(rows,anchor):
    missing=[list(g) for k,g in itertools.groupby(rows,key=lambda day:not complete(rows[day])) if k]
    longest=max(missing,key=len,default=[])
    flags=[d for d,r in rows.items() if d in anchor and complete(r)]
    with_vol=[d for d in flags if anchor[d][1]]
    def adjacent(seq):
        s=set(seq)
        return sum(a in s and b in s and comparable(a,b) for a,b in zip(rows,list(rows)[1:]))
    return dict(max_run=len(longest),bounds=list(map(str,longest[::max(1,len(longest)-1)])),
                common=len(flags),with_vol=len(with_vol),changes=adjacent(flags),
                changes_vol=adjacent(with_vol),group=pairs(rows),expanded=pairs(rows,anchor))


def sources(out):
    evidence=list(map(json.loads,read(HERE/'miacr_01.jsonl',RECEIPT).splitlines()))
    need([v['event'] for v in evidence]==['START']+8*['REQUEST','RECEIVED','FILE']+['PASS']
         and all(v['calls']==v['return_tests']==0 for v in evidence),'scope')
    yearly={}
    for i,year in enumerate(['all',*map(str,range(2015,2022))]):
        a,b,c=evidence[1+3*i:4+3*i]
        need(year==a['name']==b['name']==c['name'],'name')
        lo,hi=(FIRST,END) if not i else (date(int(year),1,1),min(END,date(int(year),12,31)))
        need((a['first'],a['last'])==(str(lo),str(hi)),'dates')
        block=table(read(ROOT/'miacr_01'/(year+'.xml'),b['sha']),lo,hi)
        need(len(block)==c['keys'] and coverage(rates(block))==c['coverage'],'coverage '+year)
        if i:
            yearly.update(block)
        else:
            full=block
        write(out,'MATCH',part=year,keys=len(block))
    need(full==yearly,'partition')
    r=list(map(json.loads,read(HERE/'ruonia_02.jsonl',PIN).splitlines()))
    need(r[-1]['event']=='PASS' and r[2]['sha']==RU,'RU')
    anchor={d:(Q(dict(fields)['ruo']),vol) for d,p,_,vol,fields in
            records(read(ROOT/'ruonia_02/all.xml',RU),FIRST,END) if p}
    need(len(anchor)==1053,'stamps')
    return rates(full),anchor


def main():
    names=['MIACR_CHECK.md','miacr_check.py','test_miacr_check.py','ruonia_check.py',
           'deposit_check.py','cbr_fx.py','bank_shape.py']
    pins=lambda:{k:digest(read(HERE/k)) for k in names}
    code=pins()
    with (HERE/'miacr_check_01.jsonl').open('x') as out:
        write(out,'START',code=code,receipt=RECEIPT,ruonia=PIN,data=RU)
        try:
            rows,anchor=sources(out)
            checked=check_print(rows)
            for j in ('R1','R2'):
                part={d:r for d,r in rows.items() if (d.year<=2018)==(j=='R1')}
                write(out,'PART',part=j,**measure(part,anchor))
            need(pins()==code,'changed script')
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,reason=str(e)[:128])
            raise
        write(out,'PASS',printed=checked,dates=len(rows),files=9)


if __name__=='__main__':
    main()
