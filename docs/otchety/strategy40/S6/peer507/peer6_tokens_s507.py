"""Independently read the original JSON numeric lexemes for just three columns."""
from decimal import Decimal
import json
from collections import Counter
import codec_s507 as codec
from exact_s507 import SIGNS,read_means,unique
from model_s507 import check,WEIGHT,natural,real,same

FIELDS={
    "support":"07431ccbc515929e250f55517c2f577ebfbb17de4c4a262d9cb204dbe6c10f27",
    "complete":"bb4c9d5e111c560aa57cbafcb27ad4d16800e011b8549190ef0720731240e9f4",
    "exclusions":"524e311c8ddc646dccd2063fe144b60eaf6d012ddf5c9fcb184f23afa14bc9bd",
    "margins":"7433ef79dd0bd32c3b200a272259fd327489f49125b237570eb3cd8096fe67ed",
}


def numeric(token):
    check(type(token) in (Decimal,int),"non-numeric sign")
    check(Decimal(token).is_finite() and token in (-1,0,1),"sign beyond grid")
    return int(token)


def forbidden(_):
    raise ValueError("nonfinite JSON value")


def scan(raw,fields):
    """The original bytes are parsed before any conventional read of the value rows."""
    idx=[fields.index(k) for k in SIGNS]
    output=[]
    for block in raw.splitlines()[1:]:
        batch=json.loads(block.decode(),parse_float=Decimal,parse_constant=forbidden,object_pairs_hook=unique)
        for row in batch:
            check(len(row)==len(fields),"width")
            output.append([row[k] for k in idx])
    return output


def signs(original,marks):
    check(len(marks)==len(original),"row number")
    fixed=[]
    kinds=Counter()
    for record,tokens in zip(original,marks):
        check(len(tokens)==len(SIGNS),"sign count")
        row=record.copy()
        for k,t in zip(SIGNS,tokens):
            if t is None:
                check(record[k] is None and natural(record["weight"])==0,"missing sign")
            else:
                check(natural(record["weight"])>0,"empty mass")
                z=numeric(t)
                check(type(record[k]) in (float,int) and z==record[k],"sign token roundtrip")
                row[k]=z
            kinds[type(t).__name__]+=1
        # The exact rational difference and all signs inside contrasts remain mandatory.
        read_means(row)
        fixed.append(row)
    return fixed,dict(kinds)


def margins(rows):
    observed=0
    for r in rows:
        n=natural(r["n"])
        base=n*float(WEIGHT)
        same(r["nominal"],base,"purchase nominal")
        same(real(r["net"])-real(r["rf"]),r["x"],"funding")
        for k in ("gross","fee","net","rf","x"):
            y=r["unit_"+k]
            if n:
                check(real(y)==real(r[k])/base,"fraction per nominal "+k)
            else:
                check(y is None,"unit without purchase")
        observed+=bool(n)
    return dict(defined=observed,missing=len(rows)-observed,fields=5,scale_bp=10000)


def inspect(name,raw,spec):
    fields=codec.parse(raw.split(b"\n",1)[0])["columns"]
    check(len(set(fields))==len(fields) and all(k and " " not in k for k in fields)
          and codec.sha(" ".join(fields).encode())==FIELDS[name],"column order")
    marks=None if name=="margins" else scan(raw,fields)
    rows=codec.rows(raw,fields)
    check(len(rows)==natural(spec["rows"]),"row pin")
    if marks is None:
        return rows,margins(rows)
    return signs(rows,marks)
