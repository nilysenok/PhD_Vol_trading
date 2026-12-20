"""One isolated schema check. Do not retain any observation from exclusions."""
import os
import json
from datetime import datetime, timezone
from published506 import HERE,REV,SHA,PUB,git,receipt,decode,unpack,require,sha

STOP="6a136defee50336e72fca0ff7af5ea7fd46339d79c7257c3804bcc716de22f69"
KEYS=("attrition","support","exclusions")


def first_types(raw):
    head,page,*_=raw.splitlines()
    cols=decode(head)["columns"]
    source=page.lstrip()
    require(source.startswith(b"["),"page")
    row,_=json.JSONDecoder().raw_decode(source[1:].lstrip().decode())
    require(len(cols)==len(row) and len(cols)==len(set(cols)),"width")
    return dict(zip(cols,[type(x).__name__ for x in row]))


def main():
    with (HERE/"mass_schema01.jsonl").open("xb") as file:
        def mark(event,**fields):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**fields)
            file.write((json.dumps(row,sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        mark("START",rev=REV,receipt=SHA,stop=STOP,script=sha((HERE/"mass_schema.py").read_bytes()),
             reader=sha((HERE/"published506.py").read_bytes()),tables=KEYS,header_and_types_only="exclusions")
        try:
            require(sha((HERE/"result01.jsonl").read_bytes())==STOP,"prefix")
            buf=git(REV,PUB+".jsonl")
            require(sha(buf)==SHA,"publication")
            a,b=map(decode,buf.splitlines())
            receipt(a,b)
            tables={}
            for name in KEYS:
                data=git(REV,PUB+"/"+name+".jsonl")
                info=b["files"][name]
                require(len(data)==info["bytes"] and sha(data)==info["sha"],"pin")
                h=decode(data.splitlines()[0])
                require(h["rows"]==info["rows"],"height")
                mark("HEADER",key=name,meta=info,columns=h["columns"],types=first_types(data))
                if name!="exclusions":
                    tables[name]=unpack(data,info)
            first=tables["support"]
            side=tables["attrition"]
            require(len(first)==80 and len({(x["book"],x["part"]) for x in first})==80,"keys")
            keys={(x["book"],x["part"],x["ticker"],x["early"],x["side"]) for x in side}
            require(len(keys)==len(side),"coarsening")
            mark("PASS",keys=len(keys),support=len(first),sides=sorted({x[-1] for x in keys}),
                early=sorted({x[-2] for x in keys}),columns=list(side[0]))
        except BaseException as e:
            mark("STOP",cause=repr(e))
            raise


if __name__=="__main__":
    main()
