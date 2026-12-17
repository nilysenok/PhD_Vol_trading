"""Actual-library temporary Parquet only; no canonical source keys/RV read."""
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ..source_s01_canonical_keys.reader import project,Stop

def check():
    names=tuple('ARTIFICIAL_'+str(i) for i in range(17));base=[dict(date=pd.Timestamp('2014-01-02'),ticker=n,rv='FORBIDDEN_POISON') for n in names]
    for kind,extra in [('nanosecond',pd.Timestamp('2014-01-03T00:00:00.000000001')),('lastday_nonmidnight',pd.Timestamp('2016-12-31T12:00:00')),('null',None)]:
        rows=base+[dict(date=extra,ticker=names[0],rv='FORBIDDEN_POISON')]
        table=pa.Table.from_pylist(rows,schema=pa.schema([('date',pa.timestamp('ns')),('ticker',pa.string()),('rv',pa.string())]))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'PURE_ONLY.parquet';pq.write_table(table,path)
            if kind=='null':
                result=project(path,'full',names);assert len(result)==17  # Undated rows are outside the declared dated predicate; no global-null proof.
                continue
            try:project(path,'full',names)
            except Stop:pass
            else:raise AssertionError(kind+' silently accepted/dropped before canonical key validation')
    print('PASS independent nanosecond/endday rejection and explicit unassigned-null scope on temporary Parquet only')

if __name__=='__main__':check()
