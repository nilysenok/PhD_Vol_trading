"""Invented dimensional and binding cases only."""
import pytest
import audit_s607_study as a


def sample():
    rows = dict.fromkeys('CDFGHIJLOPRSTUVW',0)
    rows.update({k:a.SIZES[k] for k in 'CPSVO'})
    rows.update(W=1032, I=31042, F=37*31042, J=425, R=17, D=425, G=6, U=6, T=6)
    return {k:dict(rows=v) for k,v in rows.items()}


@pytest.mark.parametrize('k',list('CDFGIJOPRSTUVW'))
def test_sizes(k):
    value=sample()
    assert a.dimensions(value)
    value[k]['rows']+=1
    assert not a.dimensions(value)


@pytest.mark.parametrize('k',sorted(a.SIZES))
def test_public(k):
    value={name:dict(rows=n) for name,n in a.SIZES.items()}
    value.update({name:dict(rows=0) for name in a.VARIABLE})
    assert a.complete(value)
    value[k]['rows']+=1
    assert not a.complete(value)


def test_headers():
    value={k:dict(rows=v) for k,v in a.SIZES.items()}
    value.update({k:dict(rows=0) for k in a.VARIABLE})
    for n in (-1,True,0.5):
        value['trades']['rows']=n
        assert not a.complete(value)
    del value['trades']
    value['other']=dict(rows=0)
    assert not a.complete(value)


def test_projection():
    assert len(set(a.ARMS))==25 and a.ARMS[0]=='REF'
    items={f'review/{key}.parquet':1 for key in ('rights','panels','ranks','holds','charges','support')}
    items.update({'review/family.json':2,'selected/result.json':3})
    for k in a.ARMS:
        fields='positions dni source_calendar rate ledger trades best5_selected decisions orders events'.split()
        if k!='REF':
            fields.append('campaigns')
        if k=='Q':
            fields.append('prefix')
        for field in fields:
            root='selected/id_'+('S6-07:'+k).encode().hex()+'_'+'a'*32
            items[f'{root}/primary/{field}.parquet']=4
    assert len(items)==283 and a.projection({**items,'other':5})==items
    key=next(p for p in items if 'prefix.parquet' in p)
    with pytest.raises(ValueError):
        a.projection({**items,key.replace('a'*32,'b'*32):6})
    del items[key]
    with pytest.raises(ValueError):
        a.projection(items)
