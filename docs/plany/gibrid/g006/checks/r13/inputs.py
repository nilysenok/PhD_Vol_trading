"""Exactly two independently filtered early S01 reads, after synthetic gate."""
from pathlib import Path
import hashlib,subprocess
import pandas as pd
from model import NAMES
ROOT=Path(__file__).resolve().parents[6]
HERE=Path(__file__).resolve().parent
CARD=ROOT/'docs/plany/gibrid/g006/reserve/R13.md'
PATH=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
EXPECT={'2016-12-31':(10955,'48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),'2018-12-31':(19557,'71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}

def check_card():
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid'
    assert CARD.read_bytes()==subprocess.check_output(['git','show','617db2c38:docs/plany/gibrid/g006/reserve/R13.md'],cwd=ROOT)
    return hashlib.sha256(CARD.read_bytes()).hexdigest()

def read(end,approved=False):
    if not approved:raise PermissionError('synthetic gate before real IO')
    if end not in EXPECT:raise ValueError('only the two registered early prefixes')
    check_card();q=pd.read_parquet(PATH,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))])
    q=q.loc[q.ticker.isin(NAMES)].sort_values(['ticker','date']).reset_index(drop=True)
    sha=hashlib.sha256(pd.util.hash_pandas_object(q,index=False).to_numpy().tobytes()).hexdigest()
    assert (len(q),sha)==EXPECT[end] and not q.duplicated(['ticker','date']).any() and not q[['ticker','date','rv']].isna().any().any()
    assert q.rv.ge(0).all() and q.rv.map(lambda v:float('-inf')<v<float('inf')).all()
    assert set(q.ticker)==set(NAMES) and q.date.between('2014-01-01',end).all()
    return q,dict(end=end,source='S01_RV_P000',rows=len(q),sha256=sha)
