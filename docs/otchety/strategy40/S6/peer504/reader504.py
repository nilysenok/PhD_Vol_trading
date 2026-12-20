"""Validate the peer's 35 summary tables before any numerical calculation."""
import json,re
import pandas as pd
from schema504 import SCHEMA,MATRIX,HERE,require,schema,digest,emit

KEYS=set(("slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units "
          "dividends scores risk moves differences composition windows shapes states amplitude intersections "
          "season delay support exclusions funnel maxT search stage margins dominance components attrition").split())
ROOT=HERE.parents[4]/"data/run/strategy40/S5/published504_matrix_01"


def unique(items):
    result=dict(items)
    require(len(items)==len(result),"duplicate JSON field")
    return result


def decode(raw):
    return json.loads(raw,object_pairs_hook=unique)


def read(path):
    require(path==path.resolve() and path.is_file() and path.stat().st_size<=16*1024**2,"location")
    return path.read_bytes()


def unpack(buf,pin,read_table,mode,attempts):
    require(digest(buf)==pin,"receipt")
    start,end=map(decode,buf.splitlines())
    require(start["event"]=="START" and end["event"]=="SUCCESS" and start["calls"]==end["calls"]==0 and
            start["scope"]["mode"]==mode and start["scope"]["N"]==attempts and
            len(KEYS)==35 and set(end["files"])==KEYS,"scope")
    tables={}
    for k,item in sorted(end["files"].items()):
        raw=read_table(k)
        require(len(raw)==item["bytes"] and digest(raw)==item["sha"],"signature "+k)
        header,*pages=map(decode,raw.splitlines())
        rows=[r for page in pages for r in page]
        cols=header["columns"]
        require(header["rows"]==len(rows)==item["rows"] and len(cols)==len(set(cols)) and
                all(len(r)==len(cols) for r in rows),"shape "+k)
        tables[k]=pd.DataFrame(rows,columns=cols)
    return tables


def pins():
    return {k:digest(read(HERE/k)) for k in ("schema504.py","reader504.py")}


def describe(t):
    return {k:dict(n=len(v),columns=list(v.columns)) for k,v in t.items()}


if __name__=="__main__":
    with (HERE/"matrix01.jsonl").open("xb") as f:
        start=pins()
        emit(f,"START",code=start,sha=MATRIX,format=SCHEMA,keys=sorted(KEYS))
        try:
            schema()
            raw=read(ROOT.with_suffix(".jsonl"))
            require(digest(raw)==MATRIX,"matrix")
            first,last=map(decode,raw.splitlines())
            print(first["event"],list(first["scope"]),last["event"],list(last),sorted(last["files"]),flush=True)
            data=unpack(raw,MATRIX,lambda k:read(ROOT/(k+".jsonl")),"matrix",None)
            layout=describe(data)
            require(sum(len(x) for x in data.values())==20352,"row counts")
            emit(f,"LOADED",layout=layout,graph=last.get("graph"))
            for k,v in data.items():
                print(k,len(v)," ".join(v.columns))
            print("READY",flush=True)
            for k in ("support","exclusions","stage","funnel","attrition","shapes","states","amplitude",
                      "maxT","windows","composition","components","scores","opportunity","dominance"):
                print(k,data[k].iloc[0].to_dict() if len(data[k]) else {})
            for k in ("support","scores","stage"):
                print(k,list(data[k].book.unique()))
            print("AUDIT_PENDING",flush=True)
            ack=input().strip()
            require(re.fullmatch("[a-f0-9]{64}",ack),"audit source")
            from review504 import audit,code
            require(digest(json.dumps(code(),sort_keys=True).encode())==ack,"code pins")
            emit(f,"CHECK",pins=code())
            result=audit(data,None)
            require(digest(json.dumps(code(),sort_keys=True).encode())==ack and pins()==start,"source drift")
            json.dumps(result,allow_nan=False)
            emit(f,"SUCCESS",**result)
        except BaseException as e:
            emit(f,"ERROR",reason=repr(e)[:800])
            raise
