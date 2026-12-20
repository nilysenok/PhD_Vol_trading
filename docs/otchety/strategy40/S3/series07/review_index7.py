"""Audit only signed forecasts and their predetermined partitions."""
import numpy as np
from flow7 import digest
from calendar7 import group,verify_base
import metals7,predictions7


def pieces(f,shared):
    live=f[:,0].astype(bool)
    left,right,initial=f[:,1:4].T
    empty=live&(left+right==0)
    splits=[('вне окна',~live),('пусто',empty&(initial==0)),('очищено',empty&(initial>0)),
            ('включения',live&(left>0)&(right==0)),('исключения',live&(right>0)&(left==0)),
            ('обе',live&(right>0)&(left>0))]
    assert (np.sum([mask for _,mask in splits],axis=0)==1).all()
    return splits+[('окно',live),('общее окно',shared)]


def verify(first,data,folder,table):
    text=verify_base(first,data,folder,table)
    if first['number']!=324:
        return text
    info=data['evidence']
    assert digest(folder/'index.npz')==info['calendar']
    text+='\n\nПри задержке. '+str(info['late'])
    out=[]
    with np.load(folder/'index.npz',allow_pickle=False) as cal:
        saved={}
        for label in ('normal','late'):
            month=info['screens'][label]['training']
            if month:
                assert min(r['dates'] for r in month)>=63 and min(r['rows'] for r in month)>=128
                text+=f"\n\nОбучение {label}. Первое окно {month[0]}, окон {len(month)}, наибольший модуль {max(r['peak'] for r in month):.8g}."
            with np.load(folder/(label+'.npz'),allow_pickle=False) as z:
                for k in ('days','tickers','net','paid','before','gross'):
                    np.testing.assert_array_equal(saved.setdefault(k,z[k]),z[k])
                idx=np.searchsorted(cal['days'],z['days'])
                np.testing.assert_array_equal(cal['days'][idx],z['days'])
                f=cal[label][idx]
                known=f[:,0].astype(bool)
                np.testing.assert_array_equal(z['available'],known)
                metals7.exact(dict(zip(predictions7.MODELS,z['forecast'].T)),~known)
                normal,late=cal['normal'][idx],cal['late'][idx]
                shared=(normal[:,0]*late[:,0]).astype(bool)
                np.testing.assert_array_equal(normal[shared],late[shared])
                annual=np.array([day<'2019' for day in z['days']])
                for part,take in [('first',annual),('second',~annual)]:
                    for sub,m in pieces(f,shared):
                        mask=take&m
                        score=group(z,mask)
                        events=set(f[mask&known,10])
                        worst='—'
                        if events and sub in ('окно','общее окно'):
                            u,v=z['forecast'][:,3:5].T
                            net=((v>.1).astype(int)-(u>.1))*z['paid']*z['net']
                            worst=round(min(net[mask&(f[:,10]!=e)].sum() for e in events),6)
                        out.append([label,part,sub,len(events),*score,worst])
                    if take.any():
                        rec=info['screens'][label]['results']['parts'][part][4]
                        if (take&known).any():
                            assert abs(group(z,take&known)[7]-rec['net_delta'])<.000051
                        else:
                            assert rec['net_delta']==0
        changed=normal[:,0]!=late[:,0]
        delta=((normal[:,1:3]*normal[:,0,None])!=(late[:,1:3]*late[:,0,None])).any(1)
        text+=f'\n\nОбщее активное окно. Дат {len(set(saved["days"][shared]))}, объявлений {len(set(normal[shared,10]))}.'
        text+=f'\n\nНа общих возможностях обеих подач A есть в {shared.sum()} строках, меняется в {changed.sum()}, Z меняется в {delta.sum()}.'
    return text+'\n\n'+table(['Срок','Часть','Даты','Анонсы','Строки','Дней','Снижение MSE','Смен',
                  'Общих потерь','До входа','Δ вал.','Δ чист.','Оплат QRES','б.п. на оплату',
                  'Без одного анонса'],out)
