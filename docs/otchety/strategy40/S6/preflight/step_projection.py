"""Fixed projection of the authenticated 1734 R-only rate calendar. No source IO."""
import numpy as np
import pandas as pd

from envelope import require
from witness import encode

START = pd.Timestamp('2014-01-01')
END = pd.Timestamp('2021-12-30')
SPLICE = pd.Timestamp('2017-12-18')


def restore(calendar):
    require(isinstance(calendar,pd.Series) and calendar.dtype==np.dtype('float64')
            and calendar.name=='stavka' and isinstance(calendar.index,pd.DatetimeIndex)
            and calendar.index.tz is None and not calendar.index.hasnans
            and calendar.index.is_unique and calendar.index.is_monotonic_increasing
            and calendar.index[-1]==END and calendar.index.equals(calendar.index.normalize()),
            '1734 nominal axis')
    day = calendar.loc[START:END]
    require(day.index.equals(pd.date_range(START,END)) and np.isfinite(day.to_numpy()).all()
            and day.iloc[0]==.055,'1734 calendar gap or initial level')
    boundary = day.ne(day.shift()) | (day.index==SPLICE)
    return day.loc[boundary].copy()


def nominal_table(calendar,record,schema,folder):
    steps = restore(calendar).rename_axis(schema['index_name']).rename(schema['name'])
    frame = pd.DataFrame(dict(date=steps.index,nominal_rate=steps.to_numpy()))
    encode(frame,record,'c105_rate_base_nominal',folder)
    return steps


def bounded_rate(data,schema):
    from io import BytesIO
    import pyarrow.parquet as pq
    column = '__index_level_0__'
    file = pq.ParquetFile(BytesIO(data))
    require(file.schema_arrow.names==['__series_value__',column]
            and str(file.schema_arrow.field(column).type)=='timestamp[ns]'
            and str(file.schema_arrow.field(0).type)=='double'
            and file.metadata.num_row_groups>0,'1734 rate physical fields')
    require(schema==dict(type='Series',shape=[file.metadata.num_rows],index_dtype='datetime64[ns]',
                         index_names=[None],name='stavka',dtype='float64'),'1734 rate schema')
    bounds = []
    for group in range(file.metadata.num_row_groups):
        rg = file.metadata.row_group(group)
        time = rg.column(1).statistics
        values = rg.column(0).statistics
        require(time and time.has_min_max and time.num_values==rg.num_rows and not time.null_count
                and values and values.has_min_max and not values.null_count and values.num_values==rg.num_rows
                and np.isfinite([values.min,values.max]).all() and time.max<=END,'1734 rate bound')
        bounds.append((time.min,time.max))
    low = min(a for a,b in bounds)
    require(low<=START and max(b for a,b in bounds)==END
            and file.metadata.num_rows==(END-low).days+1,'1734 rate extent')
    frame = pq.read_table(BytesIO(data),filters=[(column,'>=',START),(column,'<=',END)]).to_pandas()
    require(list(frame)==['__series_value__'] and frame.index.name is None,'1734 rate wrapper')
    day = frame.iloc[:,0].rename(schema['name'])
    restore(day)
    return day
