"""An independent check of every recorded holding end. No orders or market data."""
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
from io import BytesIO
import pyarrow as pa
import pyarrow.parquet as pq

DAY="Q AS AU AL AP A BH BL B CO CH C".split()
EVENING=["REF",*("E_"+p for p in DAY)]
NAMES=DAY+EVENING
SYMBOLS="AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()
FIELDS="path ticker entry stop marked sixth days over6 delayed".split()
MAX=25*31042
START=datetime(2015,1,1)
END=datetime(2021,12,31)


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def calendar(entry,stop):
    """Count Mon–Fri in (entry date, stop date]. No trading-day or holiday filter."""
    day=entry.date()
    w=day.weekday()
    require(START<=entry<stop<=END,"holding interval")
    weeks,remainder=divmod((stop.date()-day).days,7)
    count=weeks*5+sum((w+i)%7<5 for i in range(1,remainder+1))
    sixth=datetime.combine(day+timedelta(days={4:10,5:9}.get(w,8)),time(10))
    return count,sixth


def stamp(v):
    require(isinstance(v,datetime) and v.tzinfo is None and v==v,"missing or zoned timestamp")
    return v


def validate(record):
    require(set(record)==set(FIELDS),"fields")
    p,t=record["path"],record["ticker"]
    require(type(p) is type(t) is str and p in NAMES and t in SYMBOLS,"unknown key")
    entry,stop,declared=[stamp(record[k]) for k in ("entry","stop","sixth")]
    require(all(type(record[k]) is bool for k in ("over6","delayed","marked")) and
            type(record["days"]) is int,"unknown indicators")
    days,sixth=calendar(entry,stop)
    require(declared==sixth and days==record["days"],"date or count mismatch")
    over=days>6
    late=stop>sixth
    require(record["over6"] is over and record["delayed"] is late,"limit flags")
    require(not over or late,"inconsistent duration")
    return (p,t,entry.date()),(t,entry,stop,record["marked"]),days,sixth


def inspect(records,n):
    require(type(n) is int and 0<n<=MAX,"expected population")
    totals=Counter()
    books=defaultdict(Counter)
    distinct={}
    keys=set()
    for r in records:
        key,identity,days,sixth=validate(r)
        p=key[0]
        require(key not in keys,"repeated ticker and entry date")
        keys.add(key)
        t,entry,stop,mark=identity
        flags=["rows","marked" if mark else "closed"]
        if days>6:
            flags.append("over6")
        if stop>sixth:
            flags.extend(["delayed","marked_late" if mark else "closed_late"])
            distinct[identity]=days
            if days==6:
                flags.append("late_by_time_only")
                if stop.date()==sixth.date():
                    flags.append("sixth_late")
        elif stop==sixth:
            flags.extend(["equal","marked_equal" if mark else "closed_equal"])
        else:
            flags.append("before")
        totals.update(flags)
        books[p].update(flags)
    require(len(keys)==totals["rows"]==n,"incomplete audit")
    require(totals["delayed"]==totals["over6"]+totals["late_by_time_only"] and
            totals["delayed"]+totals["before"]+totals["equal"]==n,"inconsistent totals")
    columns=("rows closed marked before equal closed_equal marked_equal delayed closed_late "
             "marked_late over6 late_by_time_only sixth_late").split()
    def counts(c):
        return {k:c[k] for k in columns}
    return dict(total=counts(totals),books={p:counts(books[p]) for p in NAMES},
                distinct_late=len(distinct),late_days=dict(sorted(Counter(distinct.values()).items())))


def decode(raw,n):
    """Only holds.parquet may reach this function, after checking SHA and sizes."""
    pf=pq.ParquetFile(BytesIO(raw))
    s=pf.schema_arrow
    require(s.names==FIELDS and pf.metadata.num_rows==n,"holds metadata")
    for f in s:
        if f.name in ("path","ticker"):
            valid=pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
        elif f.name in ("entry","stop","sixth"):
            valid=pa.types.is_timestamp(f.type) and f.type.tz is None
        elif f.name=="days":
            valid=pa.types.is_integer(f.type)
        else:
            valid=pa.types.is_boolean(f.type)
        require(valid,"holds field type "+f.name)
    dataset=pf.read(use_threads=False)
    require(dataset.num_rows==n and all(col.null_count==0 for col in dataset.columns),"missing value")
    return dataset


def evaluate(table,n):
    records=(r for batch in table.to_batches(max_chunksize=4096) for r in batch.to_pylist())
    return inspect(records,n)


def enforce(summary):
    counts=summary["total"]
    require(counts["rows"]>0 and counts["delayed"]==counts["over6"]==0 and
            counts["before"]+counts["equal"]==counts["rows"],"STOP holding limit")


def positive(s):
    """The negative control must trigger both causes. It can never grant access to R."""
    require(s["total"]["rows"]==3094 and s["total"]["delayed"]==s["total"]["over6"]==13*102,
            "positive failures")
    require(s["distinct_late"]==102 and s["late_days"]=={251:17,252:68,253:17} and
            s["total"]["marked_late"]==0,"distinct long holds")
    for p,counts in s["books"].items():
        require(counts["rows"]==(238 if p in EVENING else 0) and
                counts["over6"]==counts["delayed"]==(102 if p in EVENING else 0),"positive by book")
    try:
        enforce(s)
    except ValueError as exc:
        require(str(exc)=="STOP holding limit","unexpected rejection")
        return "STOP"
    raise ValueError("positive should be blocked")
