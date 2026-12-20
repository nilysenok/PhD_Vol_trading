"""Verify text digests, the original 35 tables, three additional decompositions and the peer review."""
import json
import re
from hashlib import sha256
from pathlib import Path
from aggregate_s606 import HERE,WEIGHT,matching as sub,one,total,signed,require,NAMES,BOTH,CENTERS,published
from report_numbers import tables,render,show,D,pp
from check_totals import PAIRS,EXTRA
from peer_text import peer,PEER

SUMMARY="ececb059b19f3558e2f063955228881e7037642fbe02c57b9d1d81179f897371"
AUDIT="45f8a0509ab90f625b460464f3b3033c00826a072b1653e383d2ad7403767283"
DOCS=["REPORT","CONDITIONS","PATH","DETAILS","RISK","REVISION"]


def additional(t):
    actions=[]
    costs=[]
    for a,b in PAIRS+EXTRA:
        i,j=NAMES.index(a),NAMES.index(b)
        group=sub(t["V"],p=5,a=i,b=j)
        def number(kind):
            return D(one(group,kind=kind)["n"])
        require(number("exit")==0,"exit agreement")
        delta=(total(group,"net_a")-total(group,"net_b"))*WEIGHT
        rank=(total(group,"k_a")-total(group,"k_b"))*WEIGHT
        x,y=[one(t["C"],i=k,period="R") for k in (i,j)]
        gross,saved,interest=[(D(x[k])-D(y[k]))*WEIGHT*sgn for k,sgn in (("gross",1),("fee",-1),("rf",-1))]
        net=delta+interest
        require(abs(gross+saved-delta)<D("2e-10") and
                abs((D(x["xs"])-D(y["xs"]))*WEIGHT-net)<D("2e-10"),"all amounts")
        line=sub(t["pairs"],a=a,b=b)
        require(abs(total(line,"delta_net")-delta)<D("2e-10") and
                abs(total(line,"delta_X")-net)<D("2e-10"),"parts")
        actions.append([a+"/"+b,*[show(number(k),0) for k in ("same","entry","only_a","only_b")],
                        show(rank,4),show(total(line,"delta_K"),4)])
        costs.append([a+"/"+b,*[show(v,4) for v in (gross,saved,delta,interest,net)]])
    delta=[]
    for a,b in (("B","BZ"),("E_B","E_BZ")):
        for period in BOTH:
            key=dict(a=a,control=b,part=period)
            rows=sub(t["strata"],**key)
            contributions={}
            for r in rows:
                if int(r["weight"])>0:
                    v=contributions.setdefault(r["ticker"],D(0))
                    contributions[r["ticker"]]=v+D(r["contribution"])*(1 if r["side"]=="left" else -1)
            test=one(t["matched"],**key)
            require(abs(D(test["D"])-sum(contributions.values()))<D("2e-9"),"paper sum")
            names=sorted(contributions,key=lambda s:(-abs(contributions[s]),s))
            describe=lambda s:s+" "+show(contributions[s],4)
            count=sum(int(r["weight"])>0 and r["side"]=="left" for r in rows)
            delta.append([a+"/"+b+" "+period,str(count),*[describe(s) for s in names[:4]],
                          show(sum(contributions[s] for s in names[4:]),4)])
    return dict(actions=render(["Пара","Общие","Иной вход","Только слева","Только справа","ΔK R","ΣΔK"],actions),
                savings=render(["Пара","Валовой","Экономия платы","Δnet","Экономия ставки","ΔX"],costs),
                biggest=render(["Пара","Ячеек","Первый","Второй","Третий","Четвёртый","Остальные"],delta))


def verify(t):
    audit=[json.loads(line) for line in signed(HERE/"audit01.jsonl",AUDIT).splitlines()]
    require(audit[0]["event"]=="START" and audit[-1]["event"]=="PASS" and
            audit[0]["summary"]==SUMMARY and all(line["calls"]==0 for line in audit),"audit")
    for k,file in [("front","frontier.csv"),("gates","gates.csv")]:
        signed(HERE/file,audit[-1][k])
    for key,pin in audit[0]["code"].items():
        signed(HERE/key,pin)
    texts={k:(HERE/(k+".md")).read_text() for k in DOCS}
    proof=(HERE/"VERIFY.md").read_text()
    for k,doc in texts.items():
        require(sha256(doc.encode()).hexdigest() in proof,"doc "+k)
    out=tables(t)
    require(len(out)==35 and audit[-2]["printed"]=={k:sha256(x.encode()).hexdigest()
                                                    for k,x in out.items()},"original")
    out.update(additional(t))
    lines=0
    for key,v in out.items():
        require(sum(txt.count(v) for txt in texts.values())==1,key)
        lines+=len(v.splitlines())
    require(sum(line.startswith("|") for doc in texts.values() for line in doc.splitlines())==lines,"stray row")
    links=0
    for doc in (*texts.values(),proof):
        for href in re.findall(r'\]\(([^)#]+)',doc):
            require((HERE/href).is_file(),"link "+href)
            links+=1
    require(PEER in proof and SUMMARY in proof and AUDIT in proof,"evidence")
    print("PASS",len(out),lines,links,len(texts),"peer",*peer(t))


if __name__=="__main__":
    verify(published(SUMMARY))
