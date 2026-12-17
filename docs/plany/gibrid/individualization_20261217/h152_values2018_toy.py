"""Synthetic only: source numeric projection scope and exact released-label join."""
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from . import h152_values2018 as m


def check():
    with patch.object(m.meta,'digest',side_effect=AssertionError('unauthorized read')):
        try: m.run()
        except PermissionError: pass
        else: raise AssertionError('default grant opened')
    with tempfile.TemporaryDirectory() as directory:
        for h in (1,5,22):
            origin=datetime(2018,1,3);target=origin+timedelta(days=h)
            rows=[dict(ticker=n,date=origin,tp=target,H152_P22=0.25,rv=0.125,
                       w=999.,C=999.,M=999.,D=999.,state=999) for n in m.meta.NAMES]
            rows += [dict(rows[0],date=datetime(2019,1,3),tp=datetime(2019,2,4)),
                     dict(rows[0],date=datetime(2018,12,31),tp=datetime(2019,1,3))]
            p=Path(directory)/f'h{h}.parquet';pq.write_table(pa.Table.from_pylist(rows),p)
            table=m.project(p)
            assert table.column_names==m.COLUMNS and len(table)==17
            native=dict(names=np.array(m.meta.NAMES),s=np.array(['2018-01-03'],dtype='datetime64[D]'),
                        v=np.full((1,17),np.datetime64(target.date())),Y=np.full((1,17),0.125),
                        h=np.array(h),tag=np.array('T2019'),block=np.array('2018'),end=np.datetime64('2018-12-31'))
            key=sha256(''.join(f'{n},{origin.isoformat()},{target.isoformat()}\n' for n in m.meta.NAMES).encode()).hexdigest()
            output, report=m.validate(table,native,key,h)
            assert len(output)==17 and report['rv_Y_exact_identity']
            for field,value in [('h',np.array(99)),('tag',np.array('full')),('block',np.array('2019')),
                                ('Y',native['Y']*2),('v',native['v']+np.timedelta64(1,'D'))]:
                bad=dict(native);bad[field]=value
                try: m.validate(table,bad,key,h)
                except ValueError: pass
                else: raise AssertionError('identity mutation accepted:'+field)
            try: m.validate(table.slice(1),native,key,h)
            except ValueError: pass
            else: raise AssertionError('silent drop accepted')
    print('PASS synthetic only: default deny, exact5 projected columns, no2019, distincth, units/norescale, key/no-drop')


if __name__ == '__main__':
    check()
