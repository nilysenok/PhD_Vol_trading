"""Verify the three published tables against the signed independent review only."""
import json
from decimal import Decimal
from peer605.sample import HERE,read,digest,require,PAIRS

PIN='b28ca6a21c92600d9ab356783bf25c2a0fb0559db104a3c79edf02b45018d84d'


def check():
    raw=read(HERE/'result01.jsonl')
    require(digest(raw)==PIN,'review signature')
    head,seal,m,r,end=map(json.loads,raw.splitlines())
    require(end['event']=='SUCCESS' and seal['rows']==51186,'review status')
    text=read(HERE/'RESULT.md').decode()
    rows=[list(map(str.strip,line.strip('|').split('|'))) for line in text.splitlines()
          if line.startswith('| ')][1:]
    require(len(rows)==18,'display row count')
    a={(q[0],q[1],q[2]):q[3:6] for q in r['coverage_A']}
    for row,k in zip(rows[:4],('right_plus','buy_plus','right_minus','buy_minus')):
        require(row[1:]==[' / '.join(a['orientation',p,k]) for p in ('R1','R2')],'orientation')
    def decimal(x):
        return format(Decimal(x),'.5f').replace('.',',').replace('-','−')
    parts={(a,b,p):v for a,b,p,*v in m['rows']}
    for row,(a,b) in zip(rows[5:12],PAIRS):
        s,t=[parts[a,b,p] for p in ('R1','R2')]
        require(row[0].split(',')[0]==a+' / '+b and
                row[1:]==[str(s[0]),str(t[0]),decimal(s[-1]),decimal(t[-1])],'D')
    totals={k:v for k,*v in r['cash']}
    for row in rows[13:]:
        n,*values=totals[row[0]]
        require(int(row[1].replace(' ',''))==Decimal(n) and list(map(decimal,values))==row[2:],'portfolio')
    yes=sum(sum(s['positive']) for c in r['centers'].values() for s in c['parts'].values())
    require(yes==9 and sum(int(v[4])>0 for v in m['rows'][:12])==3,'criteria')
    print('PASS 3 tables, 82 figures')


if __name__=='__main__':
    check()
