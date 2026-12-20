"""Audit the power of the completed replacement event, separately from panel coverage."""
import csv
import sys
import numpy as np
from mixed import HERE,BASE,a,assess
import cycles86


def audit():
    dates = a.read_dates()
    _,files = assess(86,'01')
    for name,text in files.items():
        if name.endswith('.md'):
            text = text.replace('86 · REJECT','86 · INSUFFICIENT по полным циклам',1)
            text = text.replace('Команда `python3 -B mixed.py 86 01`','Команда `python3 -B audit_cycles86.py`')
            text = text.replace('Идея | Исход |','Идея | По общей книге |')
        if '--publish' in sys.argv and name.endswith('.md'):
            a.require((HERE/name).read_text()==files[name],'modified report')
            (HERE/name).write_text(text)
        a.require((HERE/name).read_text().startswith(text),name)
    for k in 'ABC':
        with np.load(BASE/'86/01'/(k+'.npz')) as z:
            events = z['cycles']
            source = z['main_source']
            fills = z['main_fills']
            a.require(len(events)==(source>=0).sum(),'events')
            months = [set(),set()]
            stocks = [set(),set()]
            for t,i,j,s,b,e,net,edge in events:
                t,i,j,s,b,e = map(int,(t,i,j,s,b,e))
                a.require(source[t,j]==i and fills[s,i]==-1 and s>=t,'sale')
                if b<0:
                    continue
                a.require(fills[b,j]==1 and b>s and not (fills[t:b,j]>0).any(),'purchase')
                a.require(k!='B' or b//9>s//9+1,'cash day')
                if not edge:
                    a.require(fills[e,j]==-1 and e>b and not (fills[b+1:e,j]<0).any(),'exit')
                    day = str(dates[t//9-144])
                    part = int(day[:4]>='2019')
                    months[part].add(day[:7])
                    stocks[part].add(j)
            counts = [(len(m),len(s)) for m,s in zip(months,stocks)]
            a.require(counts==[v[:2] for v in cycles86.coverage(z,dates)],'coverage')
            a.require(any(m<12 or s<3 for m,s in counts),'not an insufficient outcome')
    cycles86.report()
    if '--register' in sys.argv:
        rows = HERE/'RESULTS.csv'
        a.require(len(list(csv.DictReader(rows.open())))==16,'order')
        row = [17,a.digest(HERE/'PLAN.csv'),'INSUFFICIENT']
        for field in ('REPORT86.md','VERIFY86.md'):
            row.extend([field,a.digest(HERE/field)])
        with rows.open('a') as f:
            csv.writer(f,lineterminator='\n').writerow(row)


if __name__=='__main__':
    audit()
