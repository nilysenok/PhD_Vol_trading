"""Synthetic only: scalar M17, fixed-row metrics and nonadditive oracle capacity."""
import math
from unittest.mock import patch
from . import h152_metadata2018 as meta
from . import h152_descriptive_math as m
from . import h152_descriptive2018 as runner


def check():
    with patch.object(meta,'digest',side_effect=AssertionError('unauthorized read')):
        try: runner.run()
        except PermissionError: pass
        else: raise AssertionError('default read opened')
    rows=[]
    for i,name in enumerate(meta.NAMES):
        for j in range(1+(i>0)):
            rows.append(dict(ticker=name,date=f'2018-01-0{3+j}',tp='2018-01-10',
                             H152_P22=1.,rv=2. if i==0 else 1.))
    summary,papers=m.analyze(rows,meta.NAMES,22)
    expected=(1-math.log(2))/17
    assert abs(summary['m17_qlike']-expected)<1e-14
    assert abs(summary['m17_qlike']-(1-math.log(2))/len(rows))>1e-4
    assert abs(summary['name_oracle_gain']-expected)<1e-14
    assert summary['name_oracle_gain']+summary['origin_oracle_gain']>summary['m17_qlike']
    assert len(papers)==17 and papers[0]['n']==1 and papers[1]['n']==2
    perfect=[dict(r,rv=1.) for r in rows]
    result,_=m.analyze(perfect,meta.NAMES,1)
    assert all(result[k]==0. for k in ('m17_qlike','overall_oracle_gain','origin_oracle_gain','name_oracle_gain'))
    for bad in ([*rows,rows[0]],[dict(rows[0],rv=0.),*rows[1:]],rows[1:]):
        try: m.analyze(bad,meta.NAMES,5)
        except ValueError: pass
        else: raise AssertionError('invalid rows silently selected')
    print('PASS synthetic only: scalar M17 vs micro, exact unit, no mask changes, oracle/nonadditivity, default deny')


if __name__=='__main__':
    check()
