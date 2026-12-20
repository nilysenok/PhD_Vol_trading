"""Decode one already-authorized in-memory gzip blob with exact compressed/plain pins."""
from hashlib import sha256
from io import BytesIO
import gzip
import json
import math
import zlib
from model_s507 import check,natural,COLUMNS
from exact_s507 import unique

FORMAT="ef456fad5779327cea6c24af25b4ca5daa5f195171b005c47e4f0bff8ef01c86"
FIXTURES="4d4d66b6db206fda00c5f04f779d11bfb24e8eacf4314ff75225dcbf8a02d8bb"
MATRIX="61cb518affea3be1895e8993b042a1d4cc2993a18de5cd3ff1937afb14c60527"
METHOD="3c75fb4d471c7ec41f6b0269d77fb53c75a4555f43a1e12f0d81d0b2f3301b2c"
TOTAL=(28984,7962106,357035)
AUDIT="39c94feaa3de9ce234fdc294b7ea339e48698f031a8e05ab8353d96dc4a3e5dd"
MIB=1024**2


def sha(b):
    return sha256(b).hexdigest()


def number(x):
    v=float(x)
    check(math.isfinite(v),"nonfinite input")
    return v


def parse(x):
    return json.loads(x.decode("utf-8"),object_pairs_hook=unique,parse_float=number,parse_constant=number)


def compress(payload):
    f=BytesIO()
    with gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0,compresslevel=9) as sink:
        sink.write(payload)
    return f.getvalue()


def inflate(raw,info):
    check(0<natural(info["bytes"])==len(raw)<=16*MIB and sha(raw)==info["sha"],"gzip size or SHA")
    n=natural(info["plain_bytes"])
    check(0<n<=64*MIB,"plain size")
    stream=zlib.decompressobj(wbits=31)
    payload=stream.decompress(raw,n)
    check(stream.eof and not stream.unconsumed_tail and not stream.unused_data,"single gzip stream")
    check(n==len(payload) and sha(payload)==info["plain_sha"],"payload size or SHA")
    check(compress(payload)==raw,"gzip reproduction")
    return payload


def rows(payload,fields):
    check(payload.endswith(b"\n") and b"\r" not in payload,"LF framing")
    lines=payload[:-1].split(b"\n")
    check(1<=len(lines)<=500,"row blocks")
    line=parse(lines[0])
    check(set(line)=={"columns","rows"} and line["columns"]==list(fields),"layout")
    n=natural(line["rows"])
    step=max(16,(n+498)//499)
    check(len(lines)==1+(n+step-1)//step,"grouping")
    out=[]
    for block in lines[1:]:
        data=parse(block)
        check(type(data) is list and len(data)==min(step,n-len(out)),"record block size")
        for r in data:
            check(type(r) is list and len(r)==len(fields),"width")
            out.append(dict(zip(fields,r)))
    check(len(out)==n,"table length")
    return out


def restore(raw,info,fields):
    out=rows(inflate(raw,info),fields)
    check(len(out)==natural(info["rows"]),"row signature")
    return out


def packed(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def manifest(raw):
    check(sha(raw)==MATRIX,"matrix journal pin")
    first,last=map(parse,raw.splitlines())
    check((first["event"],last["event"])==("START","SUCCESS")
          and all(natural(r["calls"])==0 and r["utc"] for r in (first,last)),"sealed events")
    check(first["scope"]==dict(mode="matrix",trial="01",num="01",audit=AUDIT,
                               N=None,round="S507",calls=0),"synthetic scope")
    check(sha(packed(first["code"]))==METHOD,"method")
    refs=last["files"]
    check(set(refs)==COLUMNS,"unexpected publication")
    totals=tuple(sum(natural(q[k]) for q in refs.values()) for k in ("rows","plain_bytes","bytes"))
    check(totals==TOTAL,"dimensions")
    return refs


def assemble(refs,blobs,layout):
    check(set(refs)==set(blobs)==set(layout)==COLUMNS,"all and only 44")
    for k,x in refs.items():
        check(sha(blobs[k])==x["sha"] and len(blobs[k])==x["bytes"],"gzip seal "+k)
    out={}
    for k in sorted(refs):
        out[k]=restore(blobs[k],refs[k],layout[k])
    return out
