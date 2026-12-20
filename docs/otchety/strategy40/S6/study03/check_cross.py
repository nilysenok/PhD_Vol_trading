# coding: utf-8
"""Check published precision of the three tables in the S6 second-trio review."""
from cross_rounds import D, SIX, HERE, sha256, get, require, make_rows
from unit_return import create
import csv
import re


def number(s):
    return D(s.replace(",",".").replace("−","-").replace(" ",""))


def close(values,rendered):
    require(len(values)==len(rendered),"columns")
    for x,y in zip(values,rendered):
        require(number(y)==round(x,4),("value",x,y))
    return len(values)


def fields(line):
    return list(map(str.strip,line.strip("|").split("|")))


def goals():
    five=SIX.parent/"S5"
    old=(five/"report02/PATH.md").read_bytes()
    new=(five/"JOINT03.md").read_bytes()
    require(sha256(old).hexdigest()=="0ad60a117944d407bbda2fc2027b4fb4c589e3d572f63e73b31e571651fa5cc3","S502")
    require(sha256(new).hexdigest()=="be3c3b3933b42ab27bb257709865fae332f302c7c0e760a2d2510304e54ffc59","S503")
    result={}
    for episode,data,start in (("02",old,2),("03",new,1)):
        for line in data.decode().splitlines():
            if not line.startswith("| E_"):
                continue
            row=fields(line)
            if episode=="02" and (len(row)!=11 or not re.fullmatch("[01]{4}",row[-1])) or episode=="03" and len(row)!=6:
                continue
            if row[0] not in ("E_A","E_B","E_C","E_REF"):
                continue
            name="С5 E_REF" if row[0]=="E_REF" else "С5‑"+episode+" "+row[0]
            values=[number(x)-y for x,y in zip(row[start:start+4],map(D,("1.28","1.8","-1.9","57.8")))]
            if name in result:
                require([round(v,4) for v in values]==result[name],"previous benchmark")
            result[name]=values
    for v in get("study03/three.csv"):
        n=v["name"]
        if n=="REF" or n in ("03-A","03-B","03-C"):
            key="С6 REF" if n=="REF" else "С6‑03 "+n[3:]
            result[key]=[D(v["minus_"+k]) for k in ("sh","year","dd","days")]
    require(len(result)==11,"target count")
    return result


def verify():
    text=(SIX/"TRIPLE02.md").read_text()
    links=re.findall(r"\]\(([^()]*)\)",text)
    for k in links:
        require((SIX/k).is_file(),"link "+k)
    out=[fields(x) for x in text.splitlines() if x.startswith("| С")]
    require(len(out)==33,"display rows")
    n=0
    for row,r in zip(out[:9],make_rows()):
        require(row[1]==r["control"],"control")
        values=[r[k] for k in ("gross","saved","net","evening_gross","evening_saved","evening_net",
                               "evening_x","evening_k")]
        values[4]*=-1
        n+=close(values,row[2:])
    for row,r in zip(out[9:22],csv.DictReader(create().decode().splitlines())):
        require(row[0].endswith(" "+r["name"]),"path")
        n+=close([D(r[k]) for k in ("n","gross_bps","fee_bps","net_bps")],[row[1],*row[3:]])
    compare=goals()
    for row in out[22:]:
        n+=close(compare[row[0]],row[1:5])
    print("PASS",n,"numbers",len(links),"links")


if __name__=="__main__":
    verify()
