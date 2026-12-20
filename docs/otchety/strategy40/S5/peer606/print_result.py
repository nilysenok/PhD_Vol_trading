"""Reproduce the peer-review tables using this reviewer's terminal receipt alone."""
from hashlib import sha256
from pathlib import Path
import json
import sys
from math import fsum,isclose

HERE=Path(__file__).resolve().parent
DIGEST='bce31470e3a0c425403875c83bdc7fb970e53a9918c8d77be50d760c67318d0f'
CODE='51e1ee4f4436e15a66c9271cc6e4b4e0135043539d14af7427e1f1e445011579'
PART=('R1','R2')
CENTERS='ABC'
DAY=tuple(CENTERS)
JOINT=tuple('E_'+a for a in DAY)
COMBOS=('A/Z','A/AD','B/RH','B/BZ','C/CF','C/CU')


def require(ok):
    if not ok:
        raise ValueError('review verification')


def equal(x,y):
    require(isclose(x,y,rel_tol=0,abs_tol=2e-12))


def evidence():
    data=(HERE/'result01.jsonl').read_bytes()
    require(sha256(data).hexdigest()==DIGEST)
    start,end=map(json.loads,data.splitlines())
    packed=json.dumps(start['pins'],sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n'
    require(sha256(packed.encode()).hexdigest()==CODE)
    d=end['result']
    require(len(start['pins'])==55 and start['scope']['rows']==d['rows']==88289)
    require(start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0)
    require(d['checks']+d['extra_checks']+d['supplement']['checks']==119954)
    require(max(d['max_error'],d['extra_error'],d['supplement']['max_error'])<1.24e-12)
    require(len(d['files'])==39 and d['N']==21030 and d['calendar']==[84,28])
    require(len(d['supplement']['sessions'])==74 and len(d['tests'])==124)
    require([d['tables'][k] for k in ('support','tests','masks','sensitivity')]==[290,202,17856,516])
    require(d['comparisons']==dict(all=24,minus=152,omitted=492,plus=364))
    require(d['boundaries']==dict(fractional=1397,partitions=480,rows=6087))
    require(not d['sign_changes'] and not d['changed_signs'])
    failures={'E_'+a+'/REF/'+p for a in DAY for p in PART}
    for metric in ('X','K'):
        require(d['passed'][metric]==56)
        require({k for k,r in d['pairs'].items() if r['pass_'+metric]=='REJECT'}==failures)
    for grid,mins in [('B7',[8,8,128,128]),('B4',[4,4,16,16])]:
        require([min(v[g] for v in (r[grid] for r in d['tests'].values()))
                 for g in range(4)]==mins)
    require(d['goals']['day']==['A','B'] and d['goals']['evening']==['REF'])
    require(len(d['D'])==24 and sum(v['value']>0 for v in d['D'].values())==17)
    require(all(v['stable'] for v in d['D'].values()))
    return d


def text(x):
    if isinstance(x,float):
        return f'{x:.4f}'.replace('-','−').replace('.',',')
    return str(x)


def table(header,rows):
    def line(items):
        return '| '+' | '.join(map(text,items))+' |'
    return '\n'.join([line(header),line(['---']*len(header)),*map(line,rows)])


def gate(d):
    rows=[]
    for a,h,n in zip(DAY,(86,102,102),(62,70,70)):
        z=d['decisions'][a]
        require(z['supported']+len(z['lost'])==h)
        require(z['passed']+len(z['failed'])==n and not z['absent'])
        rows.append((a,f"{z['supported']}/{h}",f"{z['passed']}/{n}",z['stage']))
    require(d['decisions']['B']['lost']==[
        [a,b,'R2','D_'+s,str(count),'8'] for a,b,s,count in [
            ('B','BZ','right',18),('E_B','E_BZ','left',19),('E_B','E_BZ','right',18)]])
    return table(['Центр','Достаточны','Выполнены','Решение'],rows)


def costs(d):
    rows=[]
    for p in (*DAY,*JOINT):
        totals=[0]*4
        for period in PART:
            k=p+'/'+period
            steps=d['supplement']['funnel'][k]
            session=d['supplement']['sessions'][p+'/DAY/'+period]
            require(steps['ready'][0]==(15700 if period=='R1' else 12773))
            for i,(name,field) in enumerate(zip(('right','submitted','buy','prompt'),
                                                 ('allowed','selected','filled',None))):
                value=steps[name][0]
                if field:
                    require(value==session[field])
                totals[i]+=value
        row=d['day'][p+'/R']
        require(totals[2]==row['buys']==row['closed'])
        equal(row['unit']-10,row['net_bp'])
        equal(row['net_bp']*row['buys']/1700,row['net_pp'])
        rows.append((p,*totals,row['unit'],row['net_bp'],row['load'],row['net_pp']))
    return table(['Путь','Право','Подано','Куплено','В срок','До платы','net','Загрузка','Вклад net'],rows)


def controls(d):
    rows=[]
    for c in COMBOS:
        x,y=(d['costs'][k+'/R'] for k in c.split('/'))
        savings=100*(y['daily_fee']-x['daily_fee'])
        gain=100*(x['daily_net']-y['daily_net'])
        equal(gain,fsum(d['pairs'][c+'/'+r]['delta_net'] for r in PART))
        gross=gain-savings
        rows.append((c,int(x['buys']),int(y['buys']),gross,savings,gain,100*savings/gain))
    return table(['Пара','Входы','Контроль','Δ до платы','Экономия','Δnet','Доля, %'],rows)


def selection(d):
    rows=[]
    for c in COMBOS:
        def sub(name):
            values=[]
            for r in PART:
                v=d['D'][name+'/'+r]
                equal(v['weighted'][0]-v['weighted'][1],v['value'])
                equal(v['before'][0]-v['before'][1]+v['attrition']+v['weight_change'],v['value'])
                values.extend([v['mass'],v['value']])
            return values
        rows.append((c,*sub(c),*sub('E_'+c.replace('/','/E_'))))
    return table(['Пара','m₁','D₁','m₂','D₂','m₁ E','D₁ E','m₂ E','D₂ E'],rows)


def evenings(d):
    rows=[]
    for p in JOINT:
        for period in (*PART,'R'):
            z=d['night'][p+'/'+period]
            k=d['pairs'][p+'/REF/'+period]['delta_K'] if period!='R' else '—'
            equal(z['net_day']+z['net_night'],z['net_delta'])
            equal(z['net_delta']-z['rf_delta'],z['xs_delta'])
            equal(-z['xs_delta']*1700/z['buys'],z['add_xs'])
            gross=z['net_delta']+z['fee_delta']
            rows.append((p,period,z['net_day'],z['net_night'],gross,z['net_delta'],z['xs_delta'],
                         k,z['add_net'],z['add_xs']))
    return table(['Книга','Часть','День','Вечер','Δ до платы','Δnet','ΔX','ΔK','До net','До X'],rows)


def lost(d):
    rows=[]
    require(d['costs']['REF/R']['buys']==844)
    for p in JOINT:
        z=d['replacement'][p]
        n,v=z['count'],z['delta_pp']
        require(not n['held_day'] and not n['failed_day'])
        require(n['common']+n['sold_day']+n['chain_loss']==844)
        require(n['common']+n['chain_gain']==d['costs'][p+'/R']['buys']-d['night'][p+'/R']['buys'])
        evening=d['night'][p+'/R']['net_night']
        equal(v['common'],0)
        chain=v['chain_gain']+v['chain_loss']
        equal(v['sold_day']+chain,evening)
        rows.append((p,n['common'],n['sold_day'],n['chain_loss'],n['chain_gain'],v['sold_day'],
                     chain,100*evening/d['night'][p+'/R']['net_delta']))
    return table(['Путь','Общие','Прямые','Ещё потери','Новые','Прямой вклад','Цепочка','Доля, %'],rows)


def goals(d):
    ref=d['goals']['values']['REF']
    rows=[]
    for p in ('REF',*JOINT):
        values=d['goals']['values'][p]
        if p!='REF':
            require(all(x<y for x,y in zip(values,ref)))
        rows.append((p,*values))
    return table(['Книга','Sharpe','Год, %','DD, %','Дни, %'],rows)


def print_all(d):
    return [fn(d) for fn in (gate,costs,controls,selection,evenings,lost,goals)]


if __name__=='__main__':
    tables=print_all(evidence())
    if sys.argv[1:]==['verify']:
        lines=(HERE/'RESULT.md').read_text().splitlines()
        printed='\n'.join(s for s in lines if s.startswith('|'))
        require(printed=='\n'.join(tables))
        print('PASS',len(tables),sum(len(s.splitlines())-2 for s in tables))
    else:
        require(sys.argv[1:]==['preview'])
        print('\n\n'.join(tables))
