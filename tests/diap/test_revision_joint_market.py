"""Generated listings for declared J/L/P output. No publication files."""
import io
from itertools import combinations
import json
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_joint_market as j

DATES = ['2018-12-31','2019-01-03','2021-12-30']


def fixture():
    d,risk,overlap,pairs = [],[],[],[]
    for i in range(12):
        for t in range(17):
            live = t<3
            daily = [0.,-.02,.02 if t==0 else .01] if live else [0.]*3
            for day,v in zip(DATES,daily):
                d.append((i,f'X{t}',day,v,float(live and day!=DATES[0])))
            risk.append((i,f'X{t}',DATES[0] if live else None,DATES[1] if live else None,
                         DATES[-1] if not t else None,daily[1],daily[1],0.))
    for i,k in combinations(range(12),2):
        overlap.append((i,k,DATES[1],1))
        for part in j.PARTS:
            n = dict(R=3,R1=1,R2=2)[part]
            for f in j.FIELDS:
                count = n if f not in ('common','overlap') else 0 if part=='R1' else 1 if f=='overlap' else 2
                losing = part!='R1' and f in ('net','common','overlap','xs','b')
                cov = None if count<2 else 0.
                pairs.append((i,k,part,f,count,cov,None,int(losing)))
    def frame(data,cols):
        return pd.DataFrame(data,columns=cols.split())
    return dict(D=frame(d,'i t d net exp'),J=frame(risk,'i t peak bottom recovery dd sync other'),
                L=frame(overlap,'i j d overlap'),P=frame(pairs,'i j part field n cov corr loss'))


def test_print():
    text = j.summarize(fixture())
    assert text.count('BOOK ')==12
    assert text.count('\nP 0 1 ')==27
    assert 'HIST 2 0 0 1 0' in text
    assert 'TOTAL dd sync other recovered censored zero -0.3529411765 -0.3529411765 0 1 2 14' in text
    assert 'J X1 2018-12-31 2019-01-03 CENSORED 3 1' in text
    assert 'P 0 1 R1 common 0 0 NA NA' in text
    assert 'P 0 1 R net 3 1 0 NA' in text
    assert 'P 0 1 R overlap 1 1 NA NA' in text
    assert 'P 0 1 R common 2 1 0 NA' in text


@pytest.mark.parametrize('bad',['loss','overlap','sync','common','zero','dates','NA','pair'])
def test_bad(bad):
    z = fixture()
    if bad=='loss':
        z['P'].loc[0,'loss']=0
    if bad=='overlap':
        z['L'].loc[0,'d']='2022-01-01'
    if bad=='sync':
        z['J'].loc[1,['sync','other']] = [0.,-.02]
    if bad=='common':
        z['P'].loc[7,'n']=1
    if bad=='zero':
        z['J'].loc[6,'peak']=DATES[0]
    if bad=='dates':
        z['J'].loc[0,'peak']=DATES[-1]
    if bad=='NA':
        z['P'].loc[8,'corr']=0.
    if bad=='pair':
        z['P']=z['P'].iloc[1:]
    with pytest.raises(ValueError):
        j.summarize(z)


def test_seal(tmp_path,monkeypatch):
    v = j.verification
    monkeypatch.setattr(v,'STATE',tmp_path)
    a,b,c = [tmp_path/('revision_market_'+s) for s in ('author_01','check_01','compare_01.json')]
    m = {'stage':'A','status':'PASS','author_sha256':'a','check_sha256':'b','journals':['1','2'],
         'availability':{},'tables':{k:dict(rows=1,columns=1,max_delta=0.) for k in 'DTFHJLPR'}}
    c.write_text(json.dumps(m))
    monkeypatch.setattr(v,'publication',lambda path,*_:({'ref':{}},'a','1') if path==a else ({'ref':{}},'b','2'))
    monkeypatch.setattr(v,'content',lambda *_:pd.DataFrame({'i':[1]}))
    assert set(j.verified(a,b,c))==set('DJLP')
    with pytest.raises(ValueError):
        j.verified(tmp_path/'revision_market_author_1',b,c)
    m['check_sha256']='bad'
    c.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        j.verified(a,b,c)
    m['status']='ERROR'
    c.write_text(json.dumps(m))
    with pytest.raises(ValueError):
        j.verified(a,b,c)
