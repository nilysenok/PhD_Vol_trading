"""Cross-check every numeric table in the two narratives against the accepted public aggregates."""
from decimal import Decimal as D
from datetime import date
from pathlib import Path
import json
from itertools import product
from aggregate import S5,read,load,group
from tables import document,OUT,CONTROL,MAIN,TARGET
from paths import document as split,OUTPUT

REVIEW='cbe3518b968a3e66451809800c5594cc6f0e6c00da9ef5c27cd819f316167ba3'
PIN='15c8fb009ee89019dcc5ea14209c516deb89de6f24b0d1bcb5b9b6ca6f632124'
PARTS=('R1','R2')


def decode(name):
    result=[]
    previous=False
    for line in (S5/'report04'/name).read_text().splitlines():
        if line.startswith('|---'):
            previous=True
            result.append([])
        elif previous:
            if not line.startswith('| '):
                previous=False
                continue
            result[-1].append([s.strip() for cell in line[1:-1].split('|') for s in cell.split(' / ')])
    return result


def compare(actual,expected):
    checked=0
    assert len(actual)==len(expected)
    for i,(table,ref) in enumerate(zip(actual,expected),1):
        assert len(table)==len(ref),(i,len(table),len(ref))
        for row,model in zip(table,ref):
            assert len(row)==len(model),(i,row,model)
            for x,y in zip(row,model):
                if type(y)==str:
                    assert x==y,(i,x,y)
                else:
                    value=D(x.replace(' ','').replace('−','-').replace(',','.'))
                    assert not isinstance(y,float)
                    assert value==D(y).quantize(value),(i,x,y)
                    checked+=1
    return checked


def selected(data,key,**fields):
    return [q for q in data[key] if all(q[k]==v for k,v in fields.items())]


def total(rows,k):
    return sum((q[k] or 0 for q in rows),D(0))


def main(t):
    support=group(t['support'],'book part')
    clk=group(t['clock'],'book part')
    delta=group(t['differences'],'a b part')
    masks=group(t['search'],'book masks')
    rating=group(t['scores'],'book')
    a,b,c,d,e,f,g=([] for _ in range(7))
    n=D(17)*2001*5
    for k in MAIN:
        ctrl=CONTROL[k][0]
        for p in PARTS:
            z=support[k,p]
            raw=[]
            for tag in ('ACCEPT','EXCLUDE'):
                events=selected(t,'funnel',book=k,part=p,reason=tag)
                raw.append(total(events,'base_net')*n/total(events,'base_n'))
            a.append([k+' к '+ctrl,p,*[z[side+'_'+v] for v in
                     ('raw_n','matched_n','matched_dates','matched_tickers') for side in ('yes','no')],
                     z['weight'],raw[0]-raw[1],z['contrast']*10000])
            r=delta['E_'+k,'E_REF',p]
            g.append([k,p,100*clk[k,p]['net'],100*clk[k,p]['x'],100*r['net'],100*r['xs'],100*r['k']])
        q=delta[k,ctrl,'R']
        e.append([k+'−'+ctrl,100*q['gross'],-100*q['fee'],100*q['net'],-100*q['fee']/q['net']])
    for p,(slot,label),k in product(PARTS,((16,'I'),(32,'II')),('Q','T')):
        rows=selected(t,'amplitude',book=k,t=slot,part=p)
        count=total(rows,'n')
        bought=total(rows,'bought')
        lag=total(selected(t,'delay',book=k,t=slot,part=p),'logsum')
        net=total(rows,'net')
        b.append([k,p,label,count,bought,total(rows,'a')/count,total(rows,'d')/count,
                  lag*10000/bought,(net+total(rows,'fee'))*n/bought,net*n/bought])
    for p,flag in product(PARTS,(True,False)):
        shapes=[q for q in selected(t,'shapes',part=p,branch='A',accepted=flag)
                if q['state'] not in ('BELOW_T','PANEL')]
        size=lambda field:total(shapes,field)
        count=size('n')
        c.append([p+(' да' if flag else ' нет'),count,size('g1')/count,size('g2')/count,
                  size('same1'),size('same2'),size('pairs'),100*size('flat1')/size('members'),
                  100*size('flat2')/size('members')])
    for key,label,name in (('B','BI','Ослабление отката'),('B_N','BN','Сохранение роста'),
            ('B_acc','BA','Оба условия при ускорении'),('B_T','T','Оба условия при доступном движении')):
        d.append([label,name,*[10000*support[key,p]['contrast'] for p in PARTS],
                  *[support[key,p]['weight'] for p in PARTS]])
    for count,k in product((128,16),MAIN):
        q=masks[k,count]
        f.append([k+'−'+CONTROL[k][0],count,q['n'],count*q['holm'],q['nmax']])
    return [a,b,c,d,e,f,g]


def paths(t):
    a,b,c,d,e,f,g,h,i,j=([] for _ in range(10))
    s=group(t['slices'],'book group label')
    risk=group(t['risk'],'a b part basis')
    score=group(t['scores'],'book')
    tr=group(t['trades'],'book group label')
    tails=group(t['tail'],'book top')
    for p,(slot,label) in product(PARTS,((16,'I'),(32,'II'))):
        n=lambda state:total(selected(t,'windows',part=p,t=slot,state=state),'n')
        a.append([p,label,*[n(k) for k in ('MISSING','NO_BREAK','Q','LATER_Q')]])
    for p,(stage,text) in product(PARTS,(('SIGNAL','до исполнения'),('FILLED','исполнено'))):
        b.append([p+' '+text,*[total(selected(t,'states',part=p,prefix='',bits=format(v,'03b'),
                                            stage=stage),'n') for v in range(8)]])
    all_books=(*MAIN,'E_REF',*('E_'+k for k in MAIN))
    for k in MAIN:
        buy=lambda t0:total(selected(t,'funnel',book=k,t=t0),'left_n')
        net=lambda t0:total(selected(t,'funnel',book=k,t=t0),'left_net')
        lag=10000*total(selected(t,'delay',book=k),'logsum')/(buy(16)+buy(32))
        c.append([k,buy(16),buy(32),lag,*[100*total(selected(t,'funnel',book=k,t=z,part=p),'left_net')
              for p,z in product(PARTS,(16,32))],*[17*2001*5*net(z)/buy(z) for z in (16,32)]])
        d.append([k,*[100*s[k,'total','R'][name] for name in ('gi','b','fee')],
                  *[100*total(selected(t,'hours',book=k,hour=z),'net') for z in (1,2)]])
    for k in (*MAIN,'E_REF'):
        v=tr[k,'all','R']
        e.append([k,v['winners'],*[10000*v[name] for name in ('net_p5','net_p50','net_p95','lo_p50','hi_p50')]])
    for key,label in (('regime','Режим'),('vol','Колебания'),('liq','Оборот')):
        f.append([label+' −','+',*[100*s[k,key,sign]['net'] for k,sign in product(MAIN,('-1','1'))]])
    for x,y in [('A','B'),('A','C'),('B','C'),*[('E_REF',k) for k in MAIN]]:
        get=lambda kind:risk[x,y,'R',kind]
        g.append([x+' и '+y,get('calendar')['corr'],get('active')['n'],get('active')['corr'],
                  get('calendar')['joint_losses'],get('overlap')['n']])
    def day(val):
        return date.fromisoformat(val).strftime('%d.%m.%Y') if val else 'нет'
    for k in all_books:
        q,=selected(t,'dd',book=k,t='EW')
        h.append([k,score[k,]['dd'],100*q['dd'],day(q['bottom']),day(q['recovery'])])
        i.append([k,*[tails[k,v]['left']*100 for v in (1,5,10)],tails[k,5]['n']])
        j.append([k,*[total(selected(t,'funds',book=k,buy=bought),'n') for bought in (True,False)],
                 100*max(v['largest_deficit'] for v in selected(t,'funds',book=k))])
    return [a,b,c,d,e,f,g,h,i,j]


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    log=read(S5/'audit04'/'review01.jsonl',REVIEW)
    start,end=map(json.loads,log.splitlines())
    assert start['sha']==PIN and end['event']=='SUCCESS' and start['calls']==end['calls']==0
    t=load('R',PIN)
    assert OUT.read_text()==document(t) and OUTPUT.read_text()==split(t)
    for path,builder in [('REPORT.md',main),('PATH.md',paths)]:
        data=decode(path)
        print(path,len(data),compare(data,builder(t)))
