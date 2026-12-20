"""Audit only the three pinned artificial pairs, independently of trade scoring."""
from pathlib import Path
import io
import json
import pandas as pd

from wave_s606 import pins,sha,read,require,ROLES,TEMP,checked_bytes,packed
from store_s606 import IDS

HERE = Path(__file__).resolve().parent
WAVES = {
 "cash_01":"6efc0986ab91b820d56b2989551798837654ac48a5bc8281e4ecad3797ef8c04",
 "oracle_01":"bcbe99778b69d6f3b651a3ce132e941fe5d3b50f8de52fa178b258ab24d85e76",
 "matrix_01":"09290a0e9568608d6d0cb2baed368262abe79c7ed905516b2b69039640647004",
}


def source(case):
    root = TEMP/("S606_"+case)
    body = read(root/"wave.jsonl",WAVES[case])
    rows = [json.loads(x) for x in body.splitlines()]
    require(rows[0]==dict(event="START",history=0,kind=case.split("_")[0],code=pins()),"start")
    require([r["event"] for r in rows]==["START"]+(["CALL"]*26+["PUBLISHED"])*2+["PASS"],"sequence")
    require(len({x["start"]["attempt_id"] for x in rows if x["event"]=="CALL"})==52,"attempt IDs")
    for role in ROLES:
        calls = [r for r in rows if r.get("role")==role]
        data = calls[-1]
        require(data["charged"]<=256*1024**2,"budget")
        directory = root/role
        actual = {str(f.relative_to(directory)):sha(checked_bytes(f)) for f in directory.rglob("*") if f.is_file()}
        logical=sum((directory/p).stat().st_size for p in actual)
        require(0<data["logical"]==logical,"logical length")
        require(len(actual)==data["entries"]==611 and actual==data["inventory"],"inventory")
        csv = checked_bytes(directory/"attempts.csv").splitlines(True)
        require(len(csv)==27,"attempt csv")
        for i,k in enumerate(IDS):
            c = calls[i]
            require(c["registry"]==sha(b"".join(csv[:i+2])) and c["start"]["name"]==k and
                    c["start"]["attempt_id"].encode() in csv[i+1],"attempt order")
    return root,rows[-1]["result"]


def rights_audit(f,directory):
    from fixture_s606 import NUMBER
    from events_s606 import NAMES
    require(not f.REF.any(),"unexpected evening")
    require((~f.A|((f.F<f.L)&(f.L<f.H))).all(),"A range")
    require((~f.B|(f.H<f.U)).all() and (~f.BZ|f.j.ne(8)|f.B).all(),"B constraints")
    require((~f.C|f["T"]|(f.H>f.P)).all() and (~f.below_r|f.r.lt(8)).all(),"C constraints")
    for path in NAMES[1:]:
        k="S6-06:"+path
        folder,=(directory/"selected").glob("id_"+k.encode().hex()+"_*/primary")
        d=pd.read_parquet(io.BytesIO(checked_bytes(folder/"decisions.parquet")))
        require(d.source_id.tolist()==f.loc[f[path],"source_id"].tolist() and d.selected.all()
                and d.action.eq("DAY").all() and d.decision_time.tolist()==f.loc[f[path],"at"].tolist(),
                "decisions")
        require(f[path].equals(f["clean_"+path]) and f[path].equals(f["fill_"+path]),"prompt")
    if directory.parent.name=="S606_matrix_01":
        active=f[f.Q]
        require(len(active)==119*17 and set(active.den)==set(NUMBER),"panel")
        require(active.ticker.nunique()==17 and active.groupby("den").ticker.nunique().eq(17).all(),"panel names")
        for t,g in active.groupby("ticker"):
            for _,year in g.groupby(g.den.dt.year):
                require([int(year[k].sum()) for k in ("A","B","C")]==[10,9,10],"policies")
                require(len(year)==17 and len(set(zip(year.A,year.B,year.C)))==8,"combos")


def corroborate(directory):
    from fractions import Fraction as Q
    from collections import Counter,defaultdict
    from coverage_s606 import MATCHES,PARTS
    from gates_s606 import mandatory
    root=directory/"review"
    def table(name):
        return pd.read_parquet(io.BytesIO(checked_bytes(root/(name+".parquet"))))
    f=table("rights")
    rights_audit(f,directory)
    t=table("charges")
    support=table("support")
    family=json.loads(checked_bytes(root/"family.json"))
    require(len(support)==290 and set(zip(support.center,support.control,support.part,support.group))
            ==mandatory(),"support inventory")
    require(len(f)==31042 and f.source_id.is_unique and (f.Q==(f.state=="READY")).all(),"domain")
    require(len(family["rows"])==124 and len(family["match"])==24,"contrasts")
    rights={(r.ticker,r.den):r for r in f[f.Q].itertuples()}
    values=defaultdict(list)
    for x in t.itertuples():
        d=x.entry.normalize()
        require(x.entry==d+pd.Timedelta(minutes=700) and x.last==d+pd.Timedelta(minutes=1040),"timely")
        r=rights[x.ticker,d]
        require(getattr(r,"fill_"+x.path) and getattr(r,"clean_"+x.path),"purchase")
        values[x.path,x.part].append((r,(Q(x.original),Q(x.fresh),Q(x.exact))))
    counts=Counter()
    for a,b in MATCHES:
        for part,years in PARTS.items():
            tests=family["match"][f"{a}~{b}:{part}"]
            require(len(tests)==1+17+len(years),"exclusions")
            for omit,report in tests.items():
                cells=defaultdict(lambda:[[],[]])
                for r,charges in values[b,part]:
                    if omit in (r.ticker,str(r.den.year)):
                        continue
                    # Build cells using a pair of booleans or ordered location.
                    cell={"A":(int(r.O>r.U)-int(r.O<r.L),2*Q(r.C8)>Q(r.L)+Q(r.U)),
                          "B":(r.H<r.L,2*Q(r.C8)>3*Q(r.H)-Q(r.F)),
                          "C":(2*(Q(r.P)-Q(r.O))>Q(r.U)-Q(r.L),
                               2*(Q(r.C8)-Q(r.P))>Q(r.U)-Q(r.L))}[a[-1]]
                    cells[r.ticker,cell][int(not getattr(r,a))].append(charges)
                mass=0
                means=[Q(),Q(),Q()]
                for sides in cells.values():
                    w=min(map(len,sides))
                    mass+=w
                    if w:
                        for d,values_side in zip((1,-1),sides):
                            for j,col in enumerate(zip(*values_side)):
                                means[j]+=d*w*sum(col)/len(col)
                require(mass==report["weight"],"D weight")
                signs=[]
                for key,m in zip(("original","fresh","exact"),means):
                    rec=report[key]
                    if mass:
                        expected=m*10000/mass
                        sign=(expected>0)-(expected<0)
                        signs.append(sign)
                        require(Q(int(rec["num"]),int(rec["den"]))==expected
                                and rec["sign"]==sign and rec["D"]==float(expected),"exact D")
                    else:
                        require(set(rec.values())=={None},"missing")
                require(report["sign"]==(signs[0] if mass else None) and
                        report["stable"]==(len(set(signs))==1 if mass else None),"stability")
                counts[str(report["sign"])]+=1
    require(sum(counts.values())==516,"D count")
    require(sum(len(r["money"]) for r in family["decision"].values())==202,"gates")
    if not len(t):
        return dict(counts=dict(counts),trades=0,distinct=0,spread=0.)
    spans=t.groupby(["ticker","entry","last"])["original"].agg(["min","max"])
    spread=spans["max"]-spans["min"]
    return dict(counts=dict(counts),trades=len(t),distinct=len(spans),spread=max(spread,default=0.))


def check():
    ids=set()
    for case in WAVES:
        folder,info=source(case)
        h=[]
        for role in ROLES:
            h.append(corroborate(folder/role))
            require(h[-1]["trades"]==sum(info["trades"].values()),"trade count")
            require(h[-1]["counts"].get("1",0)==info["plus"] and
                    h[-1]["counts"].get("None",0)==info["absent"],"D totals")
        ids.update(x["start"]["attempt_id"] for x in map(json.loads,read(folder/"wave.jsonl").splitlines())
                   if x["event"]=="CALL")
        require(h[0]==h[1],"role fingerprints")
        yield dict(case=case,**h[0])
    require(len(ids)==156,"repeated attempt")


if __name__=="__main__":
    import os
    with (HERE/"pair_audit01.jsonl").open("xb") as file:
        def mark(status,**data):
            file.write(packed(dict(event=status,calls=0,**data)))
            file.flush()
            os.fsync(file.fileno())
        mark("START",waves=WAVES,script=sha(checked_bytes(Path(__file__).resolve())))
        try:
            for record in check():
                mark("VERIFIED",**record)
            mark("PASS",ids=156,files=3666)
        except BaseException as e:
            mark("ERROR",message=repr(e))
            raise
