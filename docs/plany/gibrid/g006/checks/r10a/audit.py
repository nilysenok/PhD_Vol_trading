"""Independent R10A blocks, cell histories and untouched M17 contributions."""
import pandas as pd
from math import log,fsum,isclose
from model import BASE,POL,AB,NAMES,LAGS,BREAK,pair,book,predict,path
from inputs import HERE,PROJECT,grids
from metrics import weighted,aggregate,saving
CACHE=PROJECT/"data/regen/gl3v_gibrid/check_r10a"
KEYS=["branch","block","h"]

def periods(year):
    for y in range(2015,year):
        for q in range(4):
            cut=pd.Timestamp(y,1+3*q,1)
            yield f"{y}Q{q+1}",cut,cut+pd.offsets.QuarterBegin(startingMonth=1)
    yield str(year),pd.Timestamp(year,1,1),pd.Timestamp(year+1,1,1)

def analyze(block,obs):
    linked=weighted(obs)
    assert len(set(r["ticker"] for w,r in linked))==17
    vals=aggregate(linked)
    output=[]
    def store(kind,rule,stat,n,changed=None,idx=None,name="",month=""):
        output.append(dict(block,status="ok" if n else "empty",kind=kind,rule=rule,ticker=name,month=month,m17=stat[0],day=stat[1],within=stat[2],
                           n=n,changed=changed,idx=idx,attempts=int(kind=="loss")))
    for name,val in vals.items():store("loss",name,val,len(linked))
    def compare(sel,parts,p,b,kind,key="",month=""):
        v=saving(sel,parts,p,b) if sel else (None,None,None)
        switch=sum(abs(log(r[p]/r[b]))>1e-12 for w,r in sel)
        alters=sum(r[p+"_idx"]!=r[b+"_idx"] for w,r in sel)
        store(kind,p+"-"+b,v,len(sel),switch,alters,key,month)
    for p,b in AB:compare(linked,vals,p,b,"contrast")
    if "Q" not in block["block"]:
        for name in NAMES:
            sub=[(w,r) for w,r in linked if r["ticker"]==name]
            parts=aggregate(sub)
            for p,b in AB:compare(sub,parts,p,b,"ticker",name)
        for month in range(1,13):
            sub=[(w,r) for w,r in linked if r["t"].month==month]
            parts=aggregate(sub)
            for p,b in AB[2:]:compare(sub,parts,p,b,"month",month=month)
        for p,b in AB:
            subset=[r for r in output if r["rule"]==p+"-"+b]
            for kind in ("ticker","month"):
                if kind=="ticker" or p=="C":
                    assert isclose(subset[0]["m17"],fsum(r["m17"] for r in subset if r["kind"]==kind and r["n"]),abs_tol=1e-12)
    return output

def decisions(df):
    verdict=[]
    for h in (1,5,22):
        for label,tests in [("A",["A-P0"]),("B",["B-A"]),("C",["C-B","C-V"])]:
            for year in (2016,2018):
                sub=df[(df.h==h)&(df.branch==year)&df.rule.isin(tests)]
                t=sub[sub.kind=="ticker"]
                names=t.loc[(t.m17>0)&(t.changed>0)].groupby("ticker").size().eq(len(tests)).sum()
                internal=sub[(sub.kind=="contrast")&sub.block.str.contains("Q")]
                wins=internal.loc[internal.m17>0].groupby("block").size().eq(len(tests)).sum()
                outer=sub[(sub.kind=="contrast")&(sub.block==str(year))]
                assert len(outer)==len(tests) and len(internal)==4*(year-2015)*len(tests)
                ok=(outer.m17>0).all() and (outer.within>0).all()
                verdict.append(dict(h=h,hyp=label,branch=year,names=names,wins=wins,
                    lower=(outer.m17>0).all(),within=(outer.within>0).all(),
                    accept=bool(ok and names>=9 and wins>=3*(year-2015))))
    return pd.DataFrame(verdict)

def audit():
    rows=[];coeff=[];forecasts=[]
    for year,group in grids():
        for h in (1,5,22):
            full={i:list(pair(*group[i],h)) for i in NAMES}
            for label,cut,end in periods(year):
                obs=[]
                key=dict(branch=year,block=label,h=h)
                for name,pairs in full.items():
                    trained=book(pairs,cut)
                    active=[predict(r,trained) for r in pairs if cut<=r["t"]<end]
                    used=[r for r in active if r["tp"] is not None and r["tp"]<end]
                    obs.extend(used)
                    for r in active:
                        eligible=r["tp"] is not None and r["tp"]<end
                        forecasts.append(dict(key,**dict(r,tp=r["tp"] if eligible else None,Y=r["Y"] if eligible else None)))
                    for code,z in trained.items():
                        coeff.append(dict(key,ticker=name,cell=str(code),n=z["n"],idx=LAGS[z["idx"]],
                              s5=z["sums"][0],s22=z["sums"][1],s63=z["sums"][2],
                              q5=z["q"][0],q22=z["q"][1],q63=z["q"][2],
                              queries=sum(code in path(r) for r in active),labeled=sum(code in path(r) for r in used)))
                rows.extend(analyze(key,obs))
    df=pd.DataFrame(rows)
    assert len(df)==1200 and df.attempts.sum()==432
    assert not df.duplicated(KEYS+["rule","kind","ticker","month"]).any()
    df.to_csv(HERE/"ledger.csv",index=False)
    CACHE.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(coeff).to_parquet(CACHE/"cells.parquet",index=False)
    pd.DataFrame(forecasts).to_parquet(CACHE/"forecast.parquet",index=False)
    verdict=decisions(df)
    verdict.to_csv(HERE/"decision.csv",index=False)
    print("cells",len(coeff),"requests",len(forecasts),"ledger",len(df))
    print(verdict.to_string(index=False))
if __name__=="__main__":audit()
