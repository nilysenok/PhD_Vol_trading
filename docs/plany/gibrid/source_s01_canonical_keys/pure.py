"""Artificial keys only; no actual source schema/key/value reads."""
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
import json,socket
from . import guard as G
from .reader import key_rows,project,summary,Stop
class Table:
    column_names=['date','ticker']
    def __init__(self,rows):self.rows=rows
    def to_pylist(self):return self.rows

def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('required metadata rejection absent')
def main():
    names=tuple('ARTIFICIAL_'+str(i) for i in range(17));rows=[dict(date=datetime(2014,1,2),ticker=n) for n in names]
    calls=[]
    def fake(path,**kwargs):
        calls.append(kwargs);assert kwargs['columns']==['date','ticker'];return Table(rows)
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no network')
    socket.socket.connect=no_socket
    try:
        actual=project('ARTIFICIAL_ONLY','full',names,fake)
        assert len(actual)==17 and summary(actual)['rows']==17
        assert calls[0]['filters']==[('date','>=',datetime(2014,1,1)),('date','<',datetime(2017,1,1))]
        for bad in (rows+[rows[0]],rows+[dict(date=None,ticker=names[0])],rows+[dict(date=datetime(2017,1,1),ticker=names[0])],
            rows+[dict(date=datetime(2014,1,3,2),ticker=names[0])],rows+[dict(date=datetime(2014,1,3),ticker='UNREGISTERED')]):
            denied(lambda:key_rows(Table(bad),names,'2014-01-01','2016-12-31'))
        table=Table(rows);table.column_names=['date','ticker','rv']
        table.to_pylist=lambda:(_ for _ in ()).throw(AssertionError('forbidden extra column decoded'))
        denied(lambda:key_rows(table,names,'2014-01-01','2016-12-31'))
        import pandas as pd
        denied(lambda:key_rows(Table(rows+[dict(date=pd.Timestamp('2016-12-31 00:00:00.000000001'),ticker=names[0])]),names,'2014-01-01','2016-12-31'))
        denied(lambda:project('ARTIFICIAL_ONLY','full2025',names,fake))
        denied(G.authorize)
        from .run import run
        with patch('docs.plany.gibrid.source_s01_canonical_keys.run.byte_sha',side_effect=AssertionError('actual source bytes before permit')), \
             patch('docs.plany.gibrid.source_s01_canonical_keys.run.project',side_effect=AssertionError('actual keys before permit')):
            denied(run)
        result=dict(passed=True,synthetic_only=True,actual_key_projections=0,actual_RV_jump_Y_decodes=0,
            keys_projection_allowed=False,numeric_read_authorized=False,model_admission=False,code_digest=G.code_digest())
    finally:socket.socket.connect=old
    (G.HERE/'PREPARATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: shared canonical keys gate synthetic; actual Parquet/key/value reads0')
if __name__=='__main__':main()
