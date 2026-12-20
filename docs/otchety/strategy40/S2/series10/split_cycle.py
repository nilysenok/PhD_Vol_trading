"""Dispatch only reviewed series 10 rounds with a unique signed admission."""
import sys
import json
from importlib import import_module
from k12dev import panel
from market import index
from series04.runner import rights
from series05.runner import enriched
from .gate import attempt,FOLDER
from . import parallel
import numpy as np
from book import price,charge
from k12dev import TEMP,sha,write
from .gate import LOG,completed,rows,sheet
from .rounds import appendix
from .split_writeup import publish


from .rounds import outcomes
from . import support


def delay_change(x,y):
    # A single decision and two previously declared execution scenarios.
    assert np.array_equal(x['day'],y['day']) and np.array_equal(x['j'],y['j'])
    assert np.array_equal(x['buy']+1,y['buy'])
    pair=(x['q']>0)&(y['q']>0)
    common=exit_change=0
    for a,b in zip(x[pair],y[pair]):
        q=int(min(a['q'],b['q']))
        common+=sum(charge(q,price(a['o'],2)))-sum(charge(q,price(b['o'],2)))
        def proceeds(row):
            lot=int(row['lot'])
            n=q//(2*lot)*lot if row['trim_q'] else 0
            value,cost=charge(q-n,price(row['x'],-2))
            if n:
                early,fee=charge(n,price(row['trim_price'],-2))
                return value-cost+early-fee
            return value-cost
        exit_change+=proceeds(b)-proceeds(a)
    size=int((y['net'][pair]-x['net'][pair]).sum())-common-exit_change
    plus=(x['q']==0)&(y['q']>0)
    lost=(x['q']>0)&(y['q']==0)
    added=int(y['net'][plus].sum())
    missed=int(x['net'][lost].sum())
    delta=int(y['net'].sum()-x['net'].sum())
    assert common+exit_change+size+added-missed==delta
    return dict(both=pair.sum(),changed=(x['o'][pair]!=y['o'][pair]).sum(),
                base_guard=(x['status']=='guard').sum(),late_guard=(y['status']=='guard').sum(),
                price=(common+exit_change)/100,buy_effect=common/100,sell_effect=exit_change/100,size=size/100,new=plus.sum(),lost=lost.sum(),
                added=added/100,missed=missed/100,delta=delta/100)


def gross_check(output,prior):
    with np.load(prior/'opportunities.npz') as data:
        old=data['X']
    with np.load(output/'base.npz') as data,np.load(output/'late.npz') as delayed:
        current=data['X']
        lag={k:delay_change(data[k],delayed[k]) for k in data.files}
    for col in ('day','j','buy'):
        assert np.array_equal(old[col],current[col])
    common=(old['q']>0)&(current['q']>0)
    for col in ('o','x','sell','guard'):
        assert np.array_equal(old[col][common],current[col][common])
    write(output/'comparison.json',dict(lag=lag,orders=len(old),matched=common.sum(),
        size=((old['q']!=current['q'])&common).sum(),other=((old['q']>0)!=(current['q']>0)).sum(),
        change=int(current['net'].sum()-old['net'].sum())/100))


def publish_checked(n,name,audit,note):
    run,done=completed(LOG,n,'run',name)
    check,checked=completed(LOG,n,'audit',audit)
    origin=run['prior']['screen']['id']
    screen,pre=completed(LOG,n,'screen',origin)
    assert check['prior']['run']['id']==name and check['prior']['screen']==run['prior']['screen']
    for start,finish in ((screen,pre),(run,done),(check,checked)):
        assert start['views']==len(rows(n)) and start['code'][f'VIEWS{n}.csv']==sha(FOLDER/f'VIEWS{n}.csv')
        assert all(sha(TEMP/start['id']/path)==h for path,h in finish['output'].items())
    assert screen['code']==run['code']==check['code']
    assert sheet(n)==(FOLDER/f'VIEWS{n}.csv').read_text() and note.strip()
    s=json.loads((TEMP/origin/'screen.json').read_text())
    d=json.loads((TEMP/name/'summary.json').read_text())
    delta=json.loads((TEMP/name/'comparison.json').read_text())
    text=outcomes(n,s,d,dict(screen=origin,run=name))
    path=FOLDER/f'OUTCOMES{n}.csv'
    if path.exists():
        assert path.read_text()==text
    else:
        path.write_text(text)
    extra=appendix(n,s,d,origin,delta,text)
    extra=extra+f" SHA-256 исходов `{sha(path)}`."
    extra=extra.replace('исполнений T. С полной','исполнений X. С полной')
    extra=extra.replace('деньги T на','деньги X на')
    extra=extra.replace('приказа покупки на один полный бар','приказов на один полный бар')
    extra=extra.replace('Другая цена','Другая цена покупки').replace('Цена на меньшем','Цена двух сторон на меньшем')
    extra=extra.replace('б.п. фактического дебета на каждой возможности, суммарно по назначениям.',
                        'б.п. дебета на фактах достижения, порог ноль. Плата уже вычтена в отклике.')
    extra=extra.replace('Δ покупок','Δ исполнений').replace('Δ до платы / Δ платы','Δ после платы / доплата')
    publish(name,audit,note.strip()+'\n\n'+extra,FOLDER,418)


def main(role,n,name,other=None):
    assert n==426
    if role=='publish':
        publish_checked(n,name,other,sys.stdin.read())
        return
    assert (role=='audit')==(other is not None)
    rule=import_module(f'series10.rules{n}')
    check=import_module(f'series10.verify{n}')
    with attempt(n,role,other or name,name if other else None) as (output,views,prior):
        p=panel()
        index(p)
        if role=='audit':
            check.reconstruct(p,views['metals'])
            check.analyze(p,prior['screen'])
            check.delay_proof(prior['run'])
            parallel.audit(p,name,n,output,FOLDER)
        else:
            rule.obtain(p,views['metals'])
            if role=='screen':
                support.run(p,output,n)
            else:
                p.screen_ok=json.loads((prior['screen']/'screen.json').read_text())['ok']
                p.rights=rights(p)
                parallel.run(p,enriched(rule),output,n)
                gross_check(output,prior['screen'])


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
