"""Independent issued-LJ and strictly mature raw-RV joins; no outer Y reader."""
import json
from .process_guard import ROOT

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
H=(1,5,22)
NATIVE=ROOT/'civil_provider_dev/data'


def anchors(native,tag):
    import numpy as np
    row=next(r for r in native['branches'] if r['branch']==tag)
    expected={'full':'2016-12-31','T2019':'2018-12-31'}
    assert row['endpoint']==expected[tag]
    days=np.arange(np.datetime64('2015-01-01'),np.datetime64(row['endpoint'])+np.timedelta64(1,'D'))
    seen=np.zeros((3,len(days),17),bool);values=np.full(seen.shape,np.nan)
    with (NATIVE/(tag+'_civil_issues.jsonl')).open('rb') as stream:
        for line in stream:
            record=json.loads(line);q=record['request']
            assert q['branch']==tag and q['h'] in H and q['name'] in NAMES and record['status']=='OK'
            date=np.datetime64(q['origin'],'D');pos=int((date-days[0]).astype(int))
            assert str(date)==q['origin'] and 0<=pos<len(days)
            h,i=H.index(q['h']),NAMES.index(q['name']);value=float.fromhex(record['denominator_hex'])
            assert not seen[h,pos,i] and np.isfinite(value) and value>0
            seen[h,pos,i]=True;values[h,pos,i]=value
    assert seen.all()
    return days,values,row['append_log_sha256']


def raw_teachers(path,tag):
    import pandas as pd
    # Project no endpoint-year RV: every eligible head target precedes its outer fit cut.
    upper={'full':'2016-01-01','T2019':'2018-01-01'}[tag]
    frame=pd.read_parquet(path,columns=['date','ticker','rv'],
        filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<',pd.Timestamp(upper))])
    assert not frame.duplicated(['date','ticker']).any()
    return {(str(row.date.date()),str(row.ticker)):float(row.rv) for row in frame.itertuples(index=False)}


def responses(arrays,take,raw,native_rows):
    import numpy as np
    h,tag=int(arrays['h']),str(arrays['tag']);hi=H.index(h);cut=arrays['cut']
    assert (arrays['train_v'][take,2]<cut).all()
    y=np.empty(len(take));lj=arrays['train_LJ'][take].copy();keys=arrays['train_key'][take]
    for key in sorted(set(keys)):
        branch,block,hh=str(key).split('_');assert branch==tag and 'Q' in block and int(hh)==h
        pos=np.flatnonzero(keys==key);selected=take[pos]
        d,i=arrays['train_row'][selected],arrays['train_i'][selected]
        with np.load(NATIVE/native_rows[str(key)]['file'],allow_pickle=False) as data:
            assert int(data['h'])==h and str(data['tag'])==tag and str(data['block'])==block
            assert data['end']<cut and (arrays['train_v'][selected,2]<=data['end']).all()
            np.testing.assert_array_equal(data['s'][d],arrays['train_s'][selected])
            np.testing.assert_array_equal(data['v'][d,i],arrays['train_v'][selected,hi])
            np.testing.assert_array_equal(data['L_J'][d,i],lj[pos]);assert data['mask19'][d,i].all()
            signed=data['Y'][d,i]
        for j,k in enumerate(selected):
            target=str(arrays['train_v'][k,hi]);name=NAMES[int(arrays['train_i'][k])]
            assert not(name=='IRAO' and target=='2015-01-20')
            y[pos[j]]=raw[target,name]
        np.testing.assert_array_equal(signed,y[pos])
    assert np.isfinite(y).all() and (y>0).all() and np.isfinite(lj).all() and (lj>0).all()
    return y/lj,y,lj
