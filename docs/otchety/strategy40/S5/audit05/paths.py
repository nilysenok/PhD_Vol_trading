"""One recorded read of a signed collection of aggregate tables. No callback."""
import os
import sys
import re
import shutil
import json
from collections import Counter
from aggregate import HERE,S5,TEMP,load,digest,read,FIX,group,edges
from effects import reconcile,stress,total,PART,KINDS,MAIN,WIDE,OTHER,PAIRS
from tables import document,coverage,fmt,panel

MIB=2**20
PIN='084e73833d21b8883a6cf002939141ec839222f1700c5cadb4472d5b63bae029'
FILES=['paths.py','effects.py','tables.py','aggregate.py','public.py']


def components(t,amounts):
    d=group(t['differences'],'a b part')
    out=['# С5‑05. Денежные разности по всем путям','',
         '[Разбор](REPORT.md) · [Сводки](published505_R_01.jsonl) · [Расчёт](../audit05/effects.py)','',
         'Из первой книги вычтена вторая. Денежные величины в п.п. по портфелю. '
         'По части покупки разность состоит из первой попытки, повтора и вечера. '
         'Перенос прибавляется при переходе к финансовой дате. Из net вычитается '
         'изменение ставки один раз. В K снятие по части покупки на раздельных рейтингах '
         'двух книг. Уникальные — снятые среди покупок только одной книги. '
         'Общие — разность снятых сумм на общих покупках, включая изменения ранга. '
         'Малые числа остаются в показательной записи.']
    cols=['Пара','Часть','Первая','Повтор','Вечер','Перенос','До платы','Плата','net','Ставка','X',
          'Снято уникальных','Снято общих','K']
    for title,pairs in [('Основные 29 пар',MAIN),('16 сопоставлений с запретом повторов',WIDE),
                        ('Прочие 27 пар',OTHER)]:
        out.append('## '+title)
        rows=[]
        for a,b in pairs:
            for p in (*PART,'R'):
                z=amounts[a,b,p]
                q=d[a,b,p]
                values=[z[k] for k in KINDS]+[-q['transfer'],q['gross'],q['fee'],q['net'],q['rf'],q['xs'],
                                             z['unique5'],z['common5'],q['k']]
                rows.append([a+'−'+b,p,*[fmt(v*100) for v in values]])
        panel(out,cols,rows)
    out+=['## Движение покупок и цены за R','',
          'Первые четыре столбца — число кампаний на объединении ключей. '
          'Изменённые исполнения имеют общий ключ и различие меток покупки либо продажи. '
          'Изменение валовой суммы равно сумме обоих гэпов, тела и выплат. '
          'Последние три столбца — разность снятых сумм каждого уровня.']
    rows=[]
    for a,b in PAIRS:
        q=d[a,b,'R']
        z=amounts[a,b,'R']
        n=[z[k+'_n'] for k in ('COMMON','ADDED','LOST','MOVED')]
        money=[z['ADDED'],z['LOST'],z['COMMON'],q['gn'],q['gi'],z['body'],q['dv']]
        money+=[z['unique'+p]+z['common'+p] for p in ('1','5','10')]
        rows.append([a+'−'+b,*n,*[fmt(v*100) for v in money]])
    panel(out,['Пара','Совпали','Новые','Утрачены','Изменены','Новые net','Утраченные net','Общие net',
               'Междневной гэп','Внутри дня','Тело','Выплаты','1%','5%','10%'],rows)
    assert len(out)<=500
    return '\n'.join(out)+'\n'


def code():
    return {f:digest((HERE/f).read_bytes()) for f in FILES}


def audit(t,mode):
    edges(t,mode)
    moves,check=reconcile(t)
    rates=stress(t)
    metrics={'TABLES':document(t),'DECOMPOSITION':components(t,moves),'COVERAGE':coverage(t,rates)}
    records={}
    for k,data in metrics.items():
        raw=data.encode()
        records[k]=dict(bytes=len(raw),lines=len(data.splitlines()),sha=digest(raw))
    kinds={'FIRST':'-', 'X':'X', 'Y':'Y','NIGHT':'-'}
    strict={}
    for label,state in kinds.items():
        cat='AGAIN' if state!='-' else label
        q=[r for r in t['reserve'] if r['book']=='E_M' and r['kind']==cat and r['state']==state]
        strict[label]=[int(total(q,f)) for f in ('wanted','wanted_lost','own_denial','strict','need_full','different')]
    denoms={}
    seen=[q for q in t['reserve'] if q['book']=='E_M']
    assert all(v['wanted'] in (0,v['n']) for v in seen)
    for name,q in [('orders',seen),('fills',[r for r in seen if r['wanted']]),
                   ('unfilled',[r for r in seen if not r['wanted']])]:
        denoms[name]=[int(total(q,k)) for k in ('accepted','need_full','different','reserve_denied')]
    assert all(a==b+c for a,b,c in zip(denoms['orders'],denoms['fills'],denoms['unfilled']))
    for i in [1,2]:
        assert denoms['orders'][i]==sum(r[i+3] for r in strict.values())
    base=[v for (_,_,j),v in rates.items() if not j]
    interactions=[v for (_,_,j),v in rates.items() if j==3]
    def symbols(subset):
        counts=Counter(r['state'] for r in subset)
        loss=Counter()
        for r in subset:
            loss.update(r['year'])
            loss.update(r['paper'])
        return dict(all=counts,omissions=loss)
    details=dict(records=records,maximum=str(check.err),equalities=check.n,keys=len(moves),strict=strict,denominators=denoms,
                 base=symbols(base),interaction=symbols(interactions))
    assert len(base)==88 and len(interactions)==8
    if mode=='matrix':
        assert strict['FIRST'][:4]==[1008,0,504,504] and strict['X'][:4]==[1015,558,0,457]
        assert strict['Y'][:4]==[1008,504,0,504] and strict['NIGHT'][:4]==[119,0,63,56]
        assert denoms==dict(orders=[4165,2187,2178,2187],fills=[3150,1629,1620,1629],
                            unfilled=[1015,558,558,558])
        assert sum(v[1] for v in strict.values())==1062 and sum(v[2] for v in strict.values())==567
    return metrics,details


def run(num,mode,pin):
    assert re.fullmatch('[0-9]{2}',num) and mode in ('fixtures','R') and re.fullmatch('[a-f0-9]{64}',pin)
    root=HERE/('review01.jsonl' if mode=='R' else 'synthetic01.jsonl')
    if mode=='fixtures':
        assert pin==PIN
    receipt=HERE/('paths_'+mode+'_'+num+'.jsonl')
    with receipt.open('x') as out:
        def log(event,**kwargs):
            print(json.dumps(dict(event=event,calls=0,**kwargs),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        before=code()
        log('START',mode=mode,code=before,receipt=pin)
        try:
            error='4c95af2ee6c1f116354e3fef845f603a5461092ae9c70dd2ace5edf8867812ea'
            proof='accbeec4821e9b383bbad278a10f77d4784553c73071e9f42004031dcea781cf'
            assert json.loads(read(HERE/'paths_fixtures_01.jsonl',error).splitlines()[-1])['event']=='ERROR'
            assert json.loads(read(HERE/'reserve_matrix01.jsonl',proof).splitlines()[-1])['event']=='SUCCESS'
            log('DIAGNOSIS',error=error,diagnostic=proof)
            head,*_,end=map(json.loads,read(root,pin).splitlines())
            assert (head['event'],end['event'])==('START','SUCCESS') and not head['calls'] and not end['calls']
            if mode=='R':
                assert head['code']=={f:before[f] for f in ('aggregate.py','public.py')}
                pins={'R':head['sha']}
            else:
                assert head['source']==before['aggregate.py'] and head['pairs']==FIX
                pins=FIX
            for name,sha in pins.items():
                target=(S5/'report05' if name=='R' else TEMP)/('published505_'+name+'_01.jsonl')
                a,b=map(json.loads,read(target,sha).splitlines())
                docs,details=audit(load(name,sha),name)
                assert code()==before and digest(target.read_bytes())==sha
                assert sum(r['bytes'] for r in details['records'].values())<MIB
                assert shutil.disk_usage(TEMP).free>(1025 if name=='R' else 9473)*MIB
                if name=='R':
                    assert b['total']+MIB<=64*MIB and b['used']+MIB<=16*MIB
                    for k,v in docs.items():
                        path=S5/'report05'/(k+'.md')
                        with path.open('x') as f:
                            f.write(v)
                        read(path,details['records'][k]['sha'])
                log('DOCUMENTS',mode=name,sha=sha,**details)
                print(name,details,flush=True)
            assert code()==before and digest(root.read_bytes())==pin
        except BaseException as e:
            log('ERROR',reason=repr(e)[:320])
            raise
        log('SUCCESS')
    print(digest(receipt.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(*sys.argv[1:])
