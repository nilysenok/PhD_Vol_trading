"""Printed-number audit and cash denominators. Read only the released projections by SHA."""
from collections import Counter
import json
from decimal import Decimal as D
from fractions import Fraction
import os
import re
import shutil
import sys
from aggregate import S5,HERE,FIX,read,load,digest,TEMP,group
from paths import audit,code,MIB
from tables import panel

FIXED='39ea0425bc6e9c2ec593bb492e9ab0f543c52aac4cf9b2a2356a173e3ef9678e'
SPLIT='accepted wanted reserve_denied own_denial wanted_lost strict need_full different'.split()


def scan(text):
    blocks=[]
    reading=False
    for line in text.splitlines():
        if line.startswith('|---'):
            blocks.append([])
            reading=True
        elif reading and line.startswith('| '):
            blocks[-1].append([s.strip() for s in line[1:-1].split('|')])
        else:
            reading=False
    return blocks


def literal(s):
    return D(s.replace('−','-').replace(',','.'))


class Verify:
    def __init__(self):
        self.n=0

    def __call__(self,line,observed):
        assert len(line)==len(observed)
        for text,expected in zip(line,observed):
            if expected is None:
                assert text=='—'
            elif isinstance(expected,str):
                assert text==expected
            else:
                x=literal(text)
                if isinstance(expected,Fraction):
                    expected=D(expected.numerator)/D(expected.denominator)
                target=D(expected)
                assert (not target)==(not x) and x==target.quantize(x),(text,str(expected))
                self.n+=1


def summarize(rows):
    return {f:sum(v[f] for v in rows) for f in SPLIT}


def finances(t):
    out=['# С5‑05. Касса заявок и касса исполнений','',
         '[Сводки](published505_R_01.jsonl) · [Проверка](../audit05/printed.py) · '
         '[Последовательность событий](../study05/paths.py)','',
         'В каждой строке проверяются две кассы одной книги. В первой исполняются '
         'все исходные покупки и измеряется потребность в деньгах при принятии заявки. '
         'Во второй деньги не добавляются, при нехватке следует отказ. '
         'Отмена относится к уже принятому первому резерву. При недостатке суммы '
         'до его открытия повтор после отмены теряет необходимое первое право. '
         'Случаев отказа при резервировании и случаев потери самой покупки может быть разное число.',
         '','## Состав по части принятия заявки','',
         'Прочие — принятые резервы без покупки и без исхода CANCEL. '
         'Три графы дефицита в первой кассе относятся к резервам будущих покупок, '
         'отмен и прочим отдельно. Графа различий остатков показывает их число '
         'до принятия по сохранённому представлению float64. Решение проверено на точной дроби.']
    rows=[]
    shadow=[]
    for name in sorted(v['book'] for v in t['scores'] if v['book']!='REF118'):
        for p in ('R1','R2'):
            def get(k):
                return [v for v in t[k] if v['book']==name and v['part']==p]
            q=get('reserve')
            summary=summarize(q)
            accepted=[r for r in q if r['accepted']]
            assert all(v['accepted'] in (0,v['n']) and v['wanted'] in (0,v['accepted']) for v in q)
            a=summarize([r for r in accepted if r['wanted']])
            b=summarize([r for r in accepted if r['outcome']=='CANCEL'])
            c=summarize([r for r in accepted if not r['wanted'] and r['outcome']!='CANCEL'])
            for k in SPLIT:
                assert a[k]+b[k]+c[k]==summary[k]
            assert a['wanted']==a['strict']+a['own_denial']+a['wanted_lost']==a['accepted']
            assert a['reserve_denied']==a['own_denial']+a['wanted_lost']
            assert sum(x['n'] for x in get('funds') if x['buy'])==a['strict']
            assert sum(x['n'] for x in get('funds'))==a['wanted']
            assert sum(x['n'] for x in get('components'))==a['wanted']
            assert sum(x['n'] for x in get('delay') if x['reason']=='CANCEL')==b['accepted']
            assert sum(x['accepted'] for x in get('delay'))==summary['accepted']
            rows.append([name,p,summary['accepted'],a['wanted'],b['accepted'],c['accepted'],
                         a['need_full'],b['need_full'],c['need_full'],summary['need_full'],summary['different']])
            parts=[]
            for kind,state in [('FIRST','-'),('AGAIN','X'),('AGAIN','Y'),('NIGHT','-')]:
                section=summarize([r for r in q if (r['kind'],r['state'])==(kind,state)])
                parts.append(section)
            for k in ('wanted','wanted_lost','strict','own_denial','reserve_denied'):
                assert sum(r[k] for r in parts)==summary[k]
            shadow.append([name,p,summary['reserve_denied'],b['reserve_denied'],c['reserve_denied'],
                           parts[1]['wanted_lost'],parts[2]['wanted_lost'],
                           *[r['own_denial'] for r in parts],a['strict']])
    panel(out,['Книга','Часть','Принято','Покупки','Отмены','Прочие','Нехватки на покупки',
               'На отмены','На прочие','Всего','Разные остатки'],rows)
    out+=['## Отказы без пополнения','',
          'Число отказов резерву разложено на будущие отмены, прочие резервы '
          'без покупки и утраченные покупки. У последних две взаимоисключающие причины. '
          'Сначала проверено исчезновение исходного права у X и Y. Собственные отказы '
          'по каждой из четырёх групп относятся к сохранившим своё право. '
          'Последний столбец показывает, сколько покупок осталось.']
    panel(out,['Книга','Часть','Отказ резерву','Отмены','Прочие','Потеря права X','Потеря права Y',
               'Свои первые','Свои X','Свои Y','Свои вечерние','Осталось'],shadow)
    assert len(rows)==len(shadow)==50
    result='\n'.join(out)+'\n'
    verify=Verify()
    for model,actual in zip((rows,shadow),scan(result)):
        assert len(model)==len(actual)
        for e,r in zip(model,actual):
            verify(r,e)
    return result,verify.n


def verify_docs(data,docs):
    verify=Verify()
    tables=scan(docs['TABLES'])
    c=group(data['clock'],'book part')
    s=group(data['scores'],'book')
    states=group(data['states'],'book part state')
    assert [len(q) for q in tables]==[26,52,24,72,26]
    for r in tables[0]:
        x=s[r[0],]
        verify(r[1:9],[x[k] for k in ('trades','sh','annual','dd','days','w5','measure','exposure')])
        verify(r[-1:],[x['dominated']])
    for r in tables[1]:
        x=c[r[0],r[1]]
        verify(r[2:],[x['n'],100*(x['net']+x['fee']),*[100*x[k] for k in
                ('fee','net','funding','x','k','reduced','clean')],x['censored'],x['rollover']])
    for r in tables[2]:
        x=states[tuple(r[:3])]
        verify(r[3:],[x['n'],x['dates'],x['stocks'],100*x['gross'],100*x['fee'],100*x['net'],x['unit'],x['hurdle']])
    for r in tables[3]:
        k,p,leg=r[:3]
        q=[v for v in data['reserve'] if (v['book'],v['part'])==(k,p)
           and (v['state'] if v['kind']=='AGAIN' else v['kind'])==leg]
        verify(r[3:],[*[sum(v[f] for v in q) for f in
               'accepted need_full different reserve_denied wanted wanted_lost own_denial strict'.split()],
               100*sum(v['retained_net'] for v in q)])
    cols=group(data['slices'],'book group label')
    ranks=group(data['tail'],'book top')
    for r in tables[4]:
        years=[cols[r[0],'year',str(y)]['net'] for y in range(2015,2022)]
        sums=[*years,sum(years),sum(z['net'] for z in data['ticker_year'] if z['book']==r[0] and z['t']=='MTLR')]
        sums.extend(ranks[r[0],j]['removed'] for j in (1,5,10))
        verify(r[1:],[x*100 for x in sums])
    deltas=group(data['differences'],'a b part')
    parts=scan(docs['DECOMPOSITION'])
    assert [len(q) for q in parts]==[87,48,81,72]
    for r in parts[0]+parts[1]+parts[2]:
        a,b=r[0].split('−')
        region=r[1]
        q=deltas[a,b,region]
        moves=[v for v in data['moves'] if (v['a'],v['b'])==(a,b) and region in (v['part'],'R')]
        result=[sum(v['net'] for v in moves if v['kind']==k) for k in ('FIRST','AGAIN','NIGHT')]
        result += [-q['transfer'],q['gross'],q['fee'],q['net'],q['rf'],q['xs']]
        result += [sum(v[key] for v in moves) for key in ('out_unique_5','out_common_5')]+[q['k']]
        verify(r[2:],[v*100 for v in result])
    for r in parts[3]:
        a,b=r[0].split('−')
        moves=[v for v in data['moves'] if (v['a'],v['b'])==(a,b)]
        def movement(field,state):
            return sum(q[field] for q in moves if q['state']==state)
        verify(r[1:5],[movement('n',x) for x in ('COMMON','ADDED','LOST','MOVED')])
        money=[movement('net',x) for x in ('ADDED','LOST','COMMON')]
        money.extend(cols[a,'total','R'][f]-cols[b,'total','R'][f] for f in ('gn','gi','b','dv'))
        money.extend(sum(v[f'out_unique_{n}'] for v in moves)+sum(v[f'out_common_{n}'] for v in moves) for n in (1,5,10))
        verify(r[5:],[x*100 for x in money])
    blocks=scan(docs['COVERAGE'])
    assert [len(q) for q in blocks]==[88,8,112]
    sup=group(data['support'],'book part')
    for r in blocks[0]:
        row=sup[tuple(r[:2])]
        verify(r[5:8],[row[k] for k in ('cells','common','weight')])
        for col,tag,field in [(3,'raw','n'),(4,'matched','n'),(8,'matched','dates'),(9,'matched','tickers')]:
            verify(r[col].split(' / '),[row[f'{tag}{i}_{field}'] for i in range(row['sides'])])
    for r in blocks[1]:
        q=sup[tuple(r[:2])]
        if q['weight']:
            v=[Fraction(x[0])*10000 for x in json.loads(q['means'])]
            verify(r[2:10],[*v,v[3]-v[1],v[3]-v[2],v[3]-v[0],v[3]-v[1]-v[2]+v[0]])
        else:
            verify(r[2:10],[None]*8)
    for r in blocks[2]:
        q=sup[tuple(r[:2])]
        j={'1−0':0,'11−10':0,'11−01':1,'11−00':2,'D×J':3}[r[2]]
        def flag(x):
            if not x['weight']:
                return 'нет'
            if x['status']!='SUPPORTED':
                return 'недобор'
            v=json.loads(x['contrasts'])[j]['signs']
            return 'спор' if len(set(v))>1 else {-1:'−',0:'0',1:'+'}[v[0]]
        assert flag(q)==r[6]
        values=[None]*3 if not q['weight'] else [Fraction(int(a),int(b))*10000
                for a,b in json.loads(q['contrasts'])[j]['ratios']]
        verify(r[3:6],values)
        for col,n in ((7,True),(8,False)):
            c=Counter(flag(x) for x in data['exclusions'] if x['book']==q['book'] and x['part']==q['part']
                  and x['excluded'].isdigit()==n)
            verify(r[col].split(' / '),[c[k] for k in ('+','−','0','спор','недобор','нет')])
    return verify.n


def run(mode,num,pin):
    assert re.fullmatch('[0-9]{2}',num) and mode in ('fixtures','R') and re.fullmatch('[a-f0-9]{64}',pin)
    if mode=='fixtures':
        assert pin==FIXED
    stem='paths_'+mode+('_02.jsonl' if mode=='fixtures' else '_01.jsonl')
    dst=HERE/('printed_'+mode+'_'+num+'.jsonl')
    with dst.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        source=digest((HERE/'printed.py').read_bytes())
        log('START',sha=pin,code=code(),module=source,mode=mode)
        try:
            a,prior,*jobs,end=map(json.loads,read(HERE/stem,pin).splitlines())
            assert a['event']=='START' and prior['event']=='DIAGNOSIS' and end['event']=='SUCCESS'
            assert a['code']==code() and a['mode']==mode and all(x['calls']==0 for x in (a,prior,*jobs,end))
            if mode=='fixtures':
                assert {j['mode']:j['sha'] for j in jobs}==FIX and len(jobs)==3
            else:
                first,last=map(json.loads,read(HERE/'review01.jsonl',a['receipt']).splitlines())
                assert first['event']=='START' and last['event']=='SUCCESS' and len(jobs)==1
                assert jobs[0]['mode']=='R' and jobs[0]['sha']==first['sha']
            for work in jobs:
                name=work['mode']
                tables=load(name,work['sha'])
                docs,details=audit(tables,name)
                assert all(work[k]==v for k,v in details.items())
                if name=='R':
                    for k,v in work['records'].items():
                        assert read(S5/'report05'/(k+'.md'),v['sha'])==docs[k].encode()
                checked=verify_docs(tables,docs)
                text,extra=finances(tables)
                data=text.encode()
                assert len(data)<65536 and len(text.splitlines())<=500
                assert shutil.disk_usage(TEMP).free>(1025 if name=='R' else 9473)*MIB
                if name=='R':
                    assert sum(m['bytes'] for m in work['records'].values())+len(data)<MIB
                    target=S5/'report05/CASH.md'
                    with target.open('xb') as f:
                        f.write(data)
                    read(target,digest(data))
                log('PRINT',mode=name,n=checked,cash=extra,bytes=len(data),sha=digest(data))
                print(name,checked,extra,len(data))
            assert a['code']==code() and source==digest((HERE/'printed.py').read_bytes())
        except BaseException as e:
            log('ERROR',reason=repr(e)[:160])
            raise
        log('SUCCESS')
    print(digest(dst.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise ValueError('enable assertions')
    run(*sys.argv[1:])
