"""Reproduce the three signed artificial pairs in memory. No real inputs or writes."""
from io import BytesIO

from publish_s603 import HERE, parse_entry, checked_bytes, versions, sha, pd, match, require
from measure_s603 import artificial
from summary_s603 import demo


def verify():
    raw = checked_bytes(HERE/"synthetic01.jsonl")
    log = list(map(parse_entry,raw.splitlines()))
    require([e["event"] for e in log]==["START"]+["FIXTURE","MATCH"]*3+["PASS"]
            and log[0]["code"]==versions() and log[0]["calls"]==log[-1]["calls"]==0,"trial protocol")
    for n,name in enumerate(("cash_02","oracle_02","matrix_02")):
        require(log[1+2*n]["label"]==name,"sample name")
        expected=log[2+2*n]
        sides=artificial(name)
        saved=[{k:pd.read_parquet(BytesIO(t.to_parquet(index=False,compression="zstd")))
                for k,t in s.items()} for s in sides]
        actual=match(*saved)
        summary=demo(name,saved[0])
        require(actual==expected["details"] and summary==expected["summary"],"sample mismatch")
        require(len(actual)==12 and len(summary)==25 and summary['matched']==129 and summary['omissions']==52 and summary["support"]==608 and
                summary["pairs"]==38 and summary["P"]==1485 and summary["composition"]==190,"scope")
        print(name,sum(x["rows"] for x in actual.values()),sum(summary.values()))
    require(log[0]["code"]==versions() and raw==checked_bytes(HERE/"synthetic01.jsonl"),"changed")
    return sha(raw)


if __name__=="__main__":
    print(verify())
