"""Aggregate-only checks of eligibility, actual launches, waiting and portfolio risk."""
from decimal import Decimal as D
from itertools import combinations
import os
import sys
import re
import json
import shutil
from aggregate import HERE,S5,FIX,load,read,digest,TEMP,group
from effects import DAY,PRE,PART,Compare,index,total
from tables import panel,fmt
from paths import MIB,code

ART='4a49165ed0d9a36cf0e075b01d30afba6a505810292d1acd015313a112858b94'
NAMES=['N','M','MA','A','MB','B','L','CP','CH','C','E_REF','E_N','E_M','E_A','E_B','E_C']


def rights(t,check):
    """The first event determines access. Do not assign resource losses to the predictor."""
    funds=index(t['reserve'],'book part')
    ledger=index(t['delay'],'book part')
    fills=index(t['components'],'book part')
    arms=group(t['states'],'book part state')
    summary=[]
    matched=0
    for pre in PRE:
        for branch in DAY:
            name=pre+branch
            for p in PART:
                rs=funds[name,p]
                for state,trigger in (('X','CANCEL'),('Y','CLOSED')):
                    first=[q for q in rs if q['kind']=='FIRST' and q['outcome']==trigger]
                    again=[q for q in rs if q['kind']=='AGAIN' and q['state']==state]
                    n=total(first,'n')
                    assert n==total(first,'accepted')==total(again,'n')
                    if state=='X':
                        assert not total(first,'wanted')
                        eligible=n-total(first,'reserve_denied')
                        assert not total(again,'own_denial')
                    else:
                        assert total(first,'wanted')==n
                        eligible=total(first,'strict')
                    assert eligible==total(again,'eligible')
                    assert n-eligible==total(again,'first_lost')
                    wanted,lost,denied,kept=[total(again,k) for k in ('wanted','wanted_lost','own_denial','strict')]
                    assert wanted==lost+denied+kept==arms[name,p,state]['n']
                    assert lost<=n-eligible and kept+denied<=eligible
                    summary.append([name,p,state,*map(int,[n,eligible,n-eligible,total(again,'accepted'),wanted,
                                                           lost,denied,kept])])
                    matched+=1
                keys=[q for q in ledger[name,p] if q['kind']=='AGAIN']
                assert not any(q['daylight'] for q in keys if q['state']=='-')
                assert sum(q['n'] for q in keys if q['state']!='-')==sum(q['n'] for q in ledger[name,p]
                        if q['kind']=='FIRST' and q['reason'] in ('CANCEL','CLOSED'))
                for kind in ('FIRST','AGAIN','NIGHT'):
                    if kind=='NIGHT' and not pre:
                        continue
                    q=[v for v in ledger[name,p] if v['kind']==kind]
                    c=[v for v in fills[name,p] if v['kind']==kind]
                    assert sum(v['n'] for v in q if v['sale']!='NOT_FILLED')==total(c,'n')
                    if kind!='AGAIN':
                        control='E_REF' if kind=='NIGHT' else 'N'
                        old=[v for v in fills[control,p] if v['kind']==kind]
                        assert total(c,'n')==total(old,'n')
                        for field in ('net','gross','fee'):
                            check(total(c,field),total(old,field))
    assert matched==96
    return summary


def movements(t):
    d=index(t['delay'],'book part kind t')
    fills=index(t['components'],'book part kind t')
    support=group(t['support'],'book part')
    stages=group(t['funnel'],'book part state')
    rows=[]
    for p in PART:
        shapes=[q for q in t['shapes'] if q['part']==p]
        for s in ('X','Y'):
            w=[q for q in shapes if q['state']==s]
            for pre in PRE:
                assert total(w,'n')==stages[pre+'M',p,s]['n']
                assert total(w,'filled')==stages[pre+'M',p,s]['filled']
                for label in ('A' if s=='X' else 'B','C_'+s+'M'):
                    r=support[pre+label,p]
                    assert r['raw0_n']+r['raw1_n']==total(w,'filled')
                full=support[pre+'C_'+s+s,p]
                for i in range(4):
                    assert sum(q['filled'] for q in w if q['grid_w'] and
                              (int(bool(q['first_d']))+2*int(q['record']))==i)==full['raw'+str(i)+'_n']
        for k,kind in [('N','FIRST'),('M','AGAIN'),('A','AGAIN'),('B','AGAIN'),('C','AGAIN')]:
            for slot in range(5,11):
                x=d[k,p,kind,slot]
                y=fills[k,p,kind,slot]
                n=total(x,'daylight')
                assert n==total(y,'n')
                lag=fmt(10000*sum(v['logsum'] or D(0) for v in x)/n) if n else '—'
                prev=fmt(10000*sum(v['initial_logsum'] or D(0) for v in x)/n) if n else '—'
                late=sum(v['n'] for v in y if v['sale']!='ON_TIME')
                rows.append([k,p,slot,*map(int,[total(x,'n'),total(x,'accepted'),n,late]),prev,lag,
                             fmt(100*total(y,'gross')),fmt(100*total(y,'fee')),fmt(100*total(y,'net'))])
    return rows


def composition(t,check):
    ledger=group(t['clock'],'book part')
    ranks=group(t['tail'],'book top')
    s=group(t['slices'],'book group label')
    rows=[]
    for k in DAY:
        a,b,c='E_'+k,'E_REF',k
        for p in (*PART,'R'):
            scope='part' if p!='R' else 'total'
            def path(v):
                return s[a,scope,p][v]-s[b,scope,p][v]-s[c,scope,p][v]
            def entry(v):
                return sum(ledger[a,i][v]-ledger[b,i][v]-ledger[c,i][v] for i in PART if p in (i,'R'))
            assert path('buy')==path('sell')==0 and path('active')<=0
            check(path('net'),0)
            check(path('xs'),path('net')-path('rf'))
            check(entry('k'),entry('entry_net')-entry('entry_out'))
            rows.append([k,p,-int(path('active')),*[fmt(x*100) for x in
                          (path('net'),path('rf'),path('xs'),entry('entry_out'),entry('k'))]])
        check(ranks[a,5]['left']-ranks[b,5]['left']-ranks[c,5]['left'],entry('k'))
    return rows


def risk(t,check):
    slices=group(t['slices'],'book group label')
    z=group(t['risk'],'a b part basis')
    losses=group(t['intersections'],'group part kind book')
    industry=[]
    for pre in PRE:
        names=[pre+i for i in 'ABC']
        for a,b in combinations(names,2):
            for p in (*PART,'R'):
                union=[z[a,b,p,v] for v in ('calendar','active','overlap')]
                assert len(union)==3
                for pos in ('n','joint_losses'):
                    assert union[0][pos]>=max(union[1][pos],union[2][pos])
                if p!='R':
                    for k,f in ((a,'loss_a'),(b,'loss_b')):
                        r=losses[a+'+'+b,p,'FIRST',k]
                        check(r['joint_loss'],union[0][f])
                        assert r['joint_loss_dates']==union[0]['joint_losses']
                industry.append([a+' + '+b,p,*[v['n'] for v in union],*[fmt(v['corr']) for v in union],
                                 *[v['joint_losses'] for v in union],
                                 *[fmt(100*union[0][k]) for k in ('loss_a','loss_b')]])
    distribution=[]
    for k in NAMES:
        goals=slices[k,'total','R']
        for g in ('year','quarter','month','t'):
            items=[v for (b,group_key,label),v in slices.items() if b==k and group_key==g]
            for f in ('net','fee','loss','profit','xs'):
                check(total(items,f),goals[f])
            left=min(items,key=lambda q:(q['net'],q['label']))
            right=max(items,key=lambda q:(q['net'],q['label']))
            gained=sum(v['net']>0 for v in items)
            count=sum(v['net']==0 for v in items)
            distribution.append([k,g,len(items),gained,count,left['label'],fmt(left['net']*100),
                     right['label'],fmt(right['net']*100),fmt(100*(goals['net']-right['net']))])
    return industry,distribution


def accounting(t):
    check=Compare()
    usage=rights(t,check)
    waiting=movements(t)
    joint=composition(t,check)
    exposure,distribution=risk(t,check)
    out=['# С5‑05. Дополнительные проверки по сводкам','',
         '[Разбор](REPORT.md) · [Касса](CASH.md) · [Условия](../CONTRAST05.md) · [Сводки](published505_R_01.jsonl)',
         '', '## Как меняется доступность повтора','',
         'Первые три счётчика относятся к исходному состоянию и наличию права в кассе с отказом. '
         'У X доступен резерв принятой отмены. У Y доступна купленная и вовремя проданная '
         'первая позиция. Принято и куплено — повтор в исходной книге. Только его покупки '
         'далее разделены на три непересекающиеся группы. У X нет нового самостоятельного '
         'отказа после доступной отмены. Нулевая покупка не даёт наблюдения доходности.']
    panel(out,['Книга','Часть','Состояние','Исходно','Есть право','Нет права','Принято','Куплено',
               'Потеря права','Свой отказ','Прошло'],usage)
    out+=['## Адрес первого решения и исполнение','',
          'У N приведена первая попытка, у остальных повтор. В графе заявок все рассматриваемые '
          'намерения, включая запреты. Вне срока включает все покупки с отсутствующей или '
          'опоздавшей продажей. Два изменения цены до покупки в б.п. от исходного решения '
          'и подтверждения. У повтора они совпадают. Денежные вклады в п.п. по части входа.']
    panel(out,['Книга','Часть','t','Заявки','Принято','Куплено','Вне срока','От решения',
               'От подтверждения','До платы','Плата','net'],waiting)
    out+=['## Изменение при объединении с вечером','',
          'Из общей книги вычтена сумма вечерней и дневной по отдельности. Повторный счёт '
          'активных бумаго-дней убран при объединении. Вклады в п.п. Ставка относится к '
          'экспозиции книги на финансовую дату. Для снятия 5% и K использована дата входа.']
    panel(out,['День','Часть','Повторный счёт','net','Ставка','X','Снято','K'],joint)
    out+=['## Совместные финансовые потери','',
          'Три основания расчёта — весь календарь, активность в одну дату и пересечение '
          'во времени. Корреляции и числа убыточных для обоих путей дат даны в том же порядке. '
          'Потери в п.п. в конце строки относятся ко всему календарю, отдельно по каждому пути.']
    panel(out,['Пара','Часть','Дат','Активны','Пересекаются','ρ всех','ρ активных','ρ пересечений',
               'Убыток всех','Активные','Пересечения','Первый','Второй'],exposure)
    out+=['## Концентрация по календарю и бумагам','',
          'Итог в п.п. по каждой группе. Единица t означает бумагу. Крайние группы '
          'определены по net, без изменения исходного состава. Последняя графа — '
          'суммарный вклад остальных групп. Отдельных новых торговых расчётов нет.']
    panel(out,['Книга','Группы','Всего','Плюс','Ноль','Минимум','net','Максимум','net','Остальные'],distribution)
    assert len(out)<=500
    return '\n'.join(out)+'\n',dict(checks=check.n,err=str(check.err),rights=len(usage),lags=len(waiting),
                                  combinations=len(joint),risk=len(exposure),groups=len(distribution))


def run(mode,num,pin):
    assert re.fullmatch('[0-9]{2}',num) and mode in ('fixtures','R') and re.fullmatch('[a-f0-9]{64}',pin)
    if mode=='fixtures':
        assert pin==ART
    dst=HERE/('detail_'+mode+'_'+num+'.jsonl')
    with dst.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        source=digest((HERE/'detail.py').read_bytes())
        log('START',sha=pin,code=code(),module=source,mode=mode)
        try:
            head,*jobs,last=map(json.loads,read(HERE/('printed_'+mode+'_01.jsonl'),pin).splitlines())
            assert head['mode']==mode and head['event']=='START' and last['event']=='SUCCESS'
            assert head['module']==digest((HERE/'printed.py').read_bytes())
            assert all(q['calls']==0 for q in (head,*jobs,last))
            stem='paths_'+mode+('_02.jsonl' if mode=='fixtures' else '_01.jsonl')
            first,prev,*docs,end=map(json.loads,read(HERE/stem,head['sha']).splitlines())
            assert (first['event'],prev['event'],end['event'])==('START','DIAGNOSIS','SUCCESS')
            assert first['code']==head['code']==code()
            assert [r['mode'] for r in docs]==[v['mode'] for v in jobs]
            if mode=='fixtures':
                assert {r['mode']:r['sha'] for r in docs}==FIX and len(jobs)==3
            else:
                a,b=map(json.loads,read(HERE/'review01.jsonl',first['receipt']).splitlines())
                assert a['event']=='START' and b['event']=='SUCCESS' and len(jobs)==1
                assert jobs[0]['mode']=='R' and docs[0]['sha']==a['sha']
            for work,old in zip(docs,jobs):
                name=work['mode']
                tables=load(name,work['sha'])
                text,checks=accounting(tables)
                blob=text.encode()
                assert sum(r['bytes'] for r in work['records'].values())+old['bytes']+len(blob)<MIB
                assert shutil.disk_usage(TEMP).free>(1025 if name=='R' else 9473)*MIB
                if name=='R':
                    target=S5/'report05/DETAIL.md'
                    with target.open('xb') as f:
                        f.write(blob)
                    read(target,digest(blob))
                log('DOCUMENT',mode=name,sha=digest(blob),bytes=len(blob),**checks)
                print(name,len(blob),checks)
            assert first['code']==code() and source==digest((HERE/'detail.py').read_bytes())
        except BaseException as e:
            log('ERROR',reason=repr(e)[:160])
            raise
        log('SUCCESS')
    print(digest(dst.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise ValueError('enable assertions')
    run(*sys.argv[1:])
