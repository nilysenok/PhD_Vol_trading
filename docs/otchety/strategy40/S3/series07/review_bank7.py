"""Audit already archived predictions on matching opportunities, new source dates and action dates."""
from datetime import date
import numpy as np
from flow7 import digest
from balances7 import LABELS
from calendar7 import group,verify_base
import metals7,predictions7


def overlap(feed,idx):
    values=np.stack([feed[k][idx] for k in LABELS])
    valid=values[:,:,0].astype(bool)
    sources=values[:,:,15].astype(int)
    assert np.array_equal(sources>0,valid)
    assert np.array_equal(values[0,:,16],values[1,:,16])
    for a,b in ((0,2),(1,3)):
        assert not (valid[b]&~valid[a]).any()
        np.testing.assert_array_equal(values[a,valid[b],:5],values[b,valid[b],:5])
        np.testing.assert_array_equal(values[a,valid[b],11:16],values[b,valid[b],11:16])
    both=valid[0]&valid[1]
    assert not (sources[0,both]==sources[1,both]).any()
    common=valid.all(0)
    shared=set.intersection(*(set(src[mask]) for src,mask in zip(sources,valid)))
    return common,shared,valid,sources


def verify(first,data,folder,table):
    text=verify_base(first,data,folder,table)
    if first['number']==329:
        return text
    info=data['evidence']
    assert digest(folder/'balance_masks.npz')==info['masks']
    assert set(info['screens'])==set(LABELS)
    text+='\n\nСтрогий календарь. '+str(info['strict'])
    out=[]
    with np.load(folder/'balance_masks.npz',allow_pickle=False) as stack:
        cal=stack['days']
        feeds={k:stack[k] for k in LABELS}
        common,shared,valid,sources=overlap(feeds,np.arange(len(cal)))
        text+=f' Всего общих дат действия {common.sum()}, источника {len(shared)}.'
        saved={}
        for i,label in enumerate(LABELS):
            month=info['screens'][label]['training']
            if month:
                assert min(r['dates'] for r in month)>=63 and min(r['rows'] for r in month)>=128
                text+=f"\n\nОбучение {label}. Первое окно {month[0]}, окон {len(month)}, наибольший модуль {max(r['peak'] for r in month):.8g}."
            with np.load(folder/(label+'.npz'),allow_pickle=False) as z:
                for k in ('days','tickers','net','paid','before','gross'):
                    np.testing.assert_array_equal(saved.setdefault(k,z[k]),z[k])
                idx=np.searchsorted(cal,z['days'])
                np.testing.assert_array_equal(cal[idx],z['days'])
                selected=feeds[label][idx]
                known=selected[:,0].astype(bool)
                np.testing.assert_array_equal(z['available'],known)
                metals7.exact(dict(zip(predictions7.MODELS,z['forecast'].T)),~known)
                tax=selected[:,16].astype(bool)
                matched,same,mask,stamp=overlap(feeds,idx)
                for d,v in zip(z['days'][known],selected[known]):
                    age=date.fromisoformat(d).toordinal()-v[15]
                    assert age==v[13] and age>0 and v[15]-v[17]==v[14]
                annual=np.array([day<'2019' for day in z['days']])
                if i==0:
                    text+=f"\n\nНа прогнозах общих дат действия {len(set(z['days'][matched]))}, записей источника {len(same)}."
                for part,take in [('first',annual),('second',~annual)]:
                    _,same,_,_=overlap(feeds,idx[take])
                    for sub,m in [('вне',~known),('срок',tax&known),('обычные',~tax&known),
                            ('обновление',known),('общие решения',matched),
                            ('общий источник',np.isin(stamp[i],list(same))),
                            ('потеря строгой',known&~mask[2+i%2])]:
                        use=take&m
                        count=len(set(stamp[i,use&known]))
                        out.append([label,part,sub,count,*group(z,use)])
                    if take.any():
                        rec=info['screens'][label]['results']['parts'][part][4]
                        if (take&known).any():
                            assert abs(group(z,take&known)[7]-rec['net_delta'])<.000051
                        else:
                            assert rec['net_delta']==0
    return text+'\n\n'+table(['Срок','Часть','Даты','Обновлений','Строки','Дней','Снижение MSE','Смен',
                  'Общих потерь','До входа','Δ вал.','Δ чист.','Оплат QRES','б.п. на оплату'],out)
