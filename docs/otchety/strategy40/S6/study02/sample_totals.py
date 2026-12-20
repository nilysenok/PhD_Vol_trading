"""Explicit synthetic-only smoke test of the CSV reader and totals."""
import csv
from io import StringIO
from aggregate_s602 import previous,screens,require,dominates,GROUPS
from check_totals import audit


def sample(label):
    import measure_s602 as reader
    from summary_s602 import summarize
    require(label in reader.WAVES,"artificial only")
    base=reader.TEMP/("S602_"+label)
    raw=reader.checked_bytes(base/"wave.jsonl")
    require(reader.sha(raw)==reader.WAVES[label],"fixture")
    log=list(map(reader.parse_entry,raw.splitlines()))
    files,=[e["inventory"] for e in log if e["event"]=="PUBLISHED" and e["role"]=="author"]
    subset=reader.select(files)
    db=reader.measure("author",base/"author",subset,lambda *a,**kw:None)
    result=summarize(base/"author",subset,db)
    return {k:list(csv.DictReader(StringIO(frame.to_csv(index=False)))) for k,frame in result.items()}


def attempt(label):
    data=sample(label)
    print(label,audit(data),flush=True)
    require(len(screens(data))==11,"gates")
    for key,field in (("time","filled"),("signals","keys"),("composition","K"),("V","k_a")):
        old=data[key][0][field]
        data[key][0][field]=str(float(old)+1)
        try:
            audit(data)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted corruption "+key)
        finally:
            data[key][0][field]=old


if __name__=="__main__":
    pool=previous()
    for axes in GROUPS.values():
        require(dominates(pool["REF"],pool["131-T"],axes),"legacy control")
        require(not dominates(pool["REF"],pool["REF"],axes),"equality")
        require(not dominates(pool["REF"],pool["126-2"],axes),"legacy frontier")
    for name in ("cash_05","oracle_02","matrix_02"):
        attempt(name)
