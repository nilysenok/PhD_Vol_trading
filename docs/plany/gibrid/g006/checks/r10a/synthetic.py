import hashlib,subprocess
from pathlib import Path
import pandas as pd
from math import isclose,log
from model import features,signal,book,pair,scores,predict,path,BREAK,BASE,POL
from metrics import weighted,aggregate,saving
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[5]
CARD="docs/plany/gibrid/g006/reserve/R10A.md"
SHA="3387e0e50dfcc30083826f80c73a28dbecae4687c4e31c59c84c34a77845f5e7"

def guard():
    assert __debug__ and PROJECT==Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_gibrid")
    git=lambda *args: subprocess.check_output(["git",*args],cwd=PROJECT)
    assert git("branch","--show-current").strip()==b"gl3-v-gibrid"
    assert git("show","aeea24396:"+CARD)==(PROJECT/CARD).read_bytes()
    assert hashlib.sha256((PROJECT/CARD).read_bytes()).hexdigest()==SHA
    print("R10A aeea24396",SHA,"PASS")

def run():
    guard()
    late=[(1080,1.,2.)]
    half=[(600,1.,2.)]+late
    assert signal(half)==(0,"ok") and signal(late)==(1,"ok")
    assert signal([(1070,1.,2.)])[1]=="no_late"
    assert signal([(1090,2.,2.)])[1]=="zero"
    assert signal([(1090,0.,1.)])[1]=="invalid" and signal([])[1]=="no_day"
    assert signal([(1101,1.,9.)]+half)==(0,"ok")
    dates=list(pd.date_range("2014-12-01",periods=122))
    rv={t:float(i+1) for i,t in enumerate(dates)}
    bars={t:late for t in dates}
    rows=features("AFLT",dates,rv,bars)
    for m in (5,22,63):
        e="E"+str(m)
        assert rows[0][e]==1e-4 and rows[0][e+"_back"]==2
        assert rows[m-1][e+"_back"]==1 and rows[m][e+"_back"]==0 and rows[m][e]==(m+1)/2
    assert rows[4]["R"] is None and rows[5]["R"]==1
    assert rows[26]["P"] is None and rows[27]["P"]==1 and rows[27]["support"]==1
    missing=features("AFLT",dates,rv,{t:b for t,b in bars.items() if t!=dates[24]})
    assert missing[25]["M"] and missing[27]["support"]==0 and missing[49]["P"] is None
    masked=features("IRAO",dates,rv,bars)
    gap=dates.index(BREAK)
    assert masked[gap+1]["M"]==1 and masked[gap+5]["E5_back"]==1 and masked[gap+6]["E5_back"]==0
    z=features("AFLT",dates,{t:0. for t in dates},bars)
    assert all(r["E5"]==1e-4 for r in z)
    for n in (1,5,22,26,27,64):
        past={t:rv[t] for t in dates[:n]}
        assert features("AFLT",dates[:n+1],past,{t:late for t in past})==rows[:n+1]
    sub=dates[::2]
    irregular=list(pair(features("AFLT",sub,rv,bars),rv,5))
    assert irregular[4]["tp"]==dates[18] and irregular[-1]["tp"] is None
    print("availability, masked gaps, zeros, support, physical truncation, personal time PASS")
    raw=list(pair(rows,rv,22))
    cut=dates[70]
    fitted=book(raw,cut)
    assert fitted[()]["n"]==48 and book(list(pair(masked,rv,22)),cut)[()]["n"]==47
    assert fitted==book([dict(r,Y=-9.) if not r["tp"] or r["tp"]>=cut else r for r in raw],cut)
    assert all(scores(r)[1]==0 for r in raw if r["tp"])
    assert predict(rows[3],fitted)["C"]==predict(rows[3],fitted)["B"]
    assert all(predict(r,fitted)["C"]==predict(r,fitted)["V"] for r in raw)
    equal=[dict(r,E5=1.,E22=1.,E63=1.,Y=0.) for r in raw]
    assert book(equal,cut)[()]["idx"]==0 and book(equal,dates[43])[()]["idx"]==1
    pos=[dict(r,Z=i%2,E5=1.,E22=2.,E63=3.,Y=(1.,3.)[i%2]) for i,r in enumerate(raw)]
    fit=book(pos,dates[110])
    assert fit[(0,0)]["idx"]==0 and fit[(0,1)]["idx"]==2
    flip=[dict(r,Z=1-r["Z"]) for r in pos]
    other=book(flip,dates[110])
    for a,b in zip(pos,flip):
        assert all(predict(a,fit)[p]==predict(b,other)[p] for p in POL)
    assert scores(dict(pos[0],Y=0.))[0]==log(.5)
    print("maturity, S22, ties, opposites, placebo, permutation PASS")
    combined=[dict(predict(r,fit),ticker=str(i)) for i in range(17) for r in pos[1:i+2]]
    w=weighted(combined)
    totals=aggregate(w)
    assert isclose(sum(x for x,r in w),1.) and totals["B"][0]==0.
    assert saving(w,totals,"B","P0")[0]>0
    assert saving(w,totals,"C","V")== (0.,0.,0.)
    print("M17 unequal axes, tied loss and decomposition PASS")

if __name__=="__main__":run()
