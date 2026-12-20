"""Pure reader for the S507 public contract. No disk access."""
import re
from codec_s507 import sha,packed,parse,inflate,restore,rows
from model_s507 import check,natural,COLUMNS,real,BOOKS

COUNT=21082
HASH="0f734ffa2cfd2cdae43f0cb71baa6a964ed844fd64a8c6d576d4bf0365d84685"
SCOPE=dict(mode="R",trial="01",round="S507",N=COUNT,decision="GO",calls=0,
           grant="54381cff7e4f89c44dac7bb8810fc3dcc3a01c58597dbfc45cd64d473e693a67",
           count="0807ecc8ad3fb24d7a6944c03e4e929a95398d44563351efd5a29f7f7ee8f005",
           audit="fd04b5aa90a3b9face03ae21b6958b53fcf1420bd03523f3e29c3b158fa1553c",
           method="206ba816f65b79e41bbdc47fd5175686be667b5d760a9c2f8847a51b518c224f",
           test="2fd47227ed70daf39726926e7686bb193ef617fd92fe8a7c05e7fc2b1883f654")
SIZE=(46276,16066288,3261269)
TRADES=dict(rows=290,plain_bytes=226093,bytes=67760,
            sha="7b4c37c1909f1cfcea48b57f62c133cc9197629785506e9ea1d7fbd05eb54b1b",
            plain_sha="0dabf4ada988cc6c593583751402989c8adf02dc45d0662286bb2a1d2e8ccf52")
METRICS="net bars nights lo hi lc hc one three six evening first".split()


def metadata(first,last):
    check(first["event"]=="START" and last["event"]=="SUCCESS","publication completion")
    for x in (first,last):
        check(natural(x["calls"])==0 and bool(x["utc"]),"journal metadata")
    check(packed(first["scope"])==packed(SCOPE),"attempt and grant")
    modules=first["code"]
    check(set(modules)==set("modules report study witness publications analyses".split()),"code names")
    check(sha(packed(modules))==SCOPE["method"],"source digest")
    refs=last["files"]
    check(set(refs)==COLUMNS and refs["trades"]==TRADES,"inventory")
    for spec in refs.values():
        check(set(spec)==set(TRADES) and all(re.fullmatch("[0-9a-f]{64}",spec[h])
                      for h in ("sha","plain_sha")),"seal")
        check(0<natural(spec["bytes"]) and 0<natural(spec["plain_bytes"]),"nonempty files")
    check(tuple(sum(natural(x[k]) for x in refs.values()) for k in ("rows","plain_bytes","bytes"))==SIZE,
          "dimensions")
    return refs


def journal(raw):
    check(sha(raw)==HASH,"R journal")
    first,last=map(parse,raw.splitlines())
    return metadata(first,last)


def quantiles(field):
    return [field+"_p"+str(x) for x in ((1,5,25,50,75,95,99) if field=="net" else (5,50,95))]


def names(record):
    n=natural(record["n"])
    fields=["group","label","n","sum_net"]
    check(record["book"] in BOOKS and (n or real(record["sum_net"])==0),"trade groups")
    if n:
        real(record["sum_net"])
        fields+=["dates","papers","winners","overnight"]
        for col in METRICS:
            key=col+"_n"
            fields.append(key)
            m=natural(record[key])
            check(m<=n and (col!="net" or m==n),"quantile count")
            if m:
                cols=quantiles(col)
                z=[real(record[k]) for k in cols]
                check(z==sorted(z),"ordered quantiles")
                fields.extend(cols)
    fields.append("book")
    check(all(v is None for k,v in record.items() if k not in fields),"unavailable quantile")
    return fields


def trades(blob,spec,layouts):
    raw=inflate(blob,spec)
    keys=parse(raw.split(b"\n",1)[0])["columns"]
    check(len(keys)==len(set(keys)) and set(keys)<=set(layouts["positive"]["trades"]),"trade columns")
    data=rows(raw,keys)
    check(len(data)==natural(spec["rows"]),"row signature")
    # Each book appends its identifier after taking the union of its observed columns.
    books={}
    for row in data:
        book=books.setdefault(row["book"],{})
        book.update(dict.fromkeys(k for k in names(row) if k!="book"))
    order=dict.fromkeys(k for book in books.values() for k in (*book,"book"))
    check(list(order)==keys,"first appearance")
    return data


def decode(refs,blobs,layouts):
    check(set(blobs)==set(refs)==COLUMNS,"receipt set")
    for k,b in blobs.items():
        check(sha(b)==refs[k]["sha"] and len(b)==refs[k]["bytes"],"gzip seal "+k)
    out={}
    for k in sorted(refs):
        if k=="trades":
            out[k]=trades(blobs[k],refs[k],layouts)
        else:
            out[k]=restore(blobs[k],refs[k],layouts["matrix"][k])
    return out
