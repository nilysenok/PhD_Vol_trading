"""Rebuild direct effects and support from observed campaigns, before reading reported decisions."""
from fractions import Fraction
from math import fsum,log
import numpy as np
import pandas as pd
from coverage_s604 import ACTIVE,EXITS,group,require,support,validate,PARTS
from matched_s604 import match,CONTROLS
from check_matched_s604 import components
from envelope import SYMBOLS



def exact(rows):
    tail=[row for row in rows if row[2]]
    whole=sum((Fraction(float(x)) for row in tail for x in row[3:]),Fraction())
    return dict(count=len(rows),dates=len({r[1] for r in rows}),papers=len({r[0] for r in rows}),
                eligible=len(tail),eligible_dates=len({r[1] for r in tail}),eligible_papers=len({r[0] for r in tail}),
                enough=len({r[1] for r in rows})>=20 and len({r[0] for r in rows})>=5,
                net=float(whole) if tail else None,sign=int(whole>0)-int(whole<0) if tail else None)


def verify_drop(entries,proof,part):
    check={"all":exact(entries)}
    for y in PARTS[part]:
        check[str(y)]=exact([r for r in entries if r[1].year!=y])
    for name in SYMBOLS:
        check[name]=exact([r for r in entries if r[0]!=name])
    require(check=={k:r for k,r in proof.items() if k!="prefix"},"direct effect omissions")


def verify_effects(e,f,ranks,F):
    from fractions_s604 import margin
    wanted=list(ACTIVE)+[b for a,b in EXITS]
    h=F.loc[F.path.isin(wanted)&F.session.eq("DAY")&F.entry.notna()]
    lookup={(r.path,r.source_id):r for r in h.itertuples(index=False)}
    index={r.source_id:r for r in f.itertuples(index=False)}
    amount={(r.path,r.ticker,r.vhod):r for r in ranks.itertuples(index=False) if r.part!="R"}
    require(len(lookup)==len(e)==len(h),"effects scope")
    for x in e.itertuples():
        r=lookup.pop((x.path,x.source_id))
        entry=amount[x.path,r.i,r.entry]
        require((r.i,r.den,r.entry,r.price,r.closed_same,r.over6,entry.mark,entry.part,entry.value,entry.carry)==
                (x.ticker,x.den,x.entered,x.P,x.clean,x.over6,x.marked,x.part,x.net,x.carry),"effect binding")
        require(r.exit==x.sold_at or pd.isna(r.exit) and pd.isna(x.sold_at),"effect sale")
        order=index[x.source_id]
        center=x.path[-1]
        g=Fraction(order.M) if center=="A" else Fraction(order.U)
        surplus=margin(g,x.P)>0
        below=center=="C" and x.P<order.f1
        require(str(g)==x.G and (x.positive,x.opened_through,x.opened_under)==
                (surplus,Fraction(x.P)>=g,below),"target")
        untouched=(x.past_high<0 and x.past_close<0 and not x.wait_high and not x.wait_loss)
        require(x.spare==(x.known and surplus and not below and untouched) and
                x.known==(x.wait_bar>=0 and x.entered==x.den+pd.Timedelta(minutes=850)),"spare range")
        require(abs(r.wait*10000-x.delay)<=1e-10 and
                abs(x.after_fee-10000*log(float(g)/x.P)+10)<=1e-10,"entry price")


def groups(e,f,ranks,primary,family,expected):
    validate(f)
    verify_effects(e,f,ranks,primary["F"])
    rows=support(f,"independent")
    require(match(f,ranks,"independent")==family["match"],"D all signed weights")
    ledger=components(f,ranks,primary,family["match"])
    for part in PARTS:
        block=e[e.part==part]
        for x,control in CONTROLS.items():
            for side in ("left","right"):
                r=family["match"][x+"_"+part]["all"][side]
                rows.append(group(x,control,part,"D_"+side,r["dates"],r["papers"],r["buys"]))
        for x,h in EXITS:
            act={v.source_id:v for v in block[block.path==x].itertuples()}
            passive={v.source_id:v for v in block[block.path==h].itertuples()}
            common=[]
            early=[]
            spare=[(a.ticker,a.den,bool(a.clean),a.net) for a in act.values() if a.spare]
            for key in act.keys()&passive.keys():
                a,b=act[key],passive[key]
                require((a.ticker,a.den,a.entered,a.entry_bar,a.P)==(b.ticker,b.den,b.entered,b.entry_bar,b.P),
                        "shared prefix")
                require(pd.isna(b.sold_at) or a.sold_at<=b.sold_at,"active later")
                common.append((a.ticker,a.den,True,a.net,-b.net))
                if not (a.marked or b.marked) and a.sold_at<b.sold_at:
                    early.append(common[-1])
            k=x+"_"+part
            require(exact(common)==family["early"][k]["prefix"],"common prefix")
            verify_drop(early,family["early"][k],part)
            verify_drop(spare,family["margin"][k],part)
            for tag,v,other in (("spare",spare,"G"),("common",common,h),("early",early,h)):
                r=exact(v)
                rows.append(group(x,other,part,tag,r["dates"],r["papers"],len(v)))
    def sort(z):
        return z.sort_values(["center","control","part","group"]).reset_index(drop=True)
    require(len(rows)==192,"support")
    pd.testing.assert_frame_equal(sort(pd.DataFrame(rows))[expected.columns],sort(expected),check_exact=True)
    return ledger


def omissions(family,ledger):
    data=[]
    for key,tests in family["match"].items():
        center,part=key.split("_")
        for exclusion,stats in tests.items():
            row=dict(center=center,part=part,exclusion=exclusion)
            for name,v in stats.items():
                if isinstance(v,dict):
                    row.update({name+"_"+k:x for k,x in v.items() if k not in ("above","below")})
                else:
                    row[name]=v
            if exclusion=="all":
                row.update(ledger[center,part])
            data.append(row)
    other=[]
    for test in ("early","margin"):
        for key,block in family[test].items():
            p,part=key.rsplit("_",1)
            for removed,r in block.items():
                other.append(dict(p=p,part=part,test=test,exclusion=removed,**r))
    require(len(data)==172 and len(other)==528,"direct exposure")
    return dict(matched=pd.DataFrame(data),direct=pd.DataFrame(other))


def clean(e,panels,family):
    rows=[]
    for part,years in PARTS.items():
        z=panels[panels.den.dt.year.isin(years)]
        for p in ACTIVE:
            obj=family["earnings"][p+"_"+part]
            f=z.loc[z.path==p]
            ref=z.loc[z.path=="REF"] if p.startswith("E_") else z.iloc[:0]
            a=e[(e.path==p)&(e.part==part)&~e.clean.astype(bool)]
            tail=e[(e.path==p)&(e.part=="R1")].carry if part=="R2" else []
            def units(seq):
                return sum(map(Fraction,map(float,seq)),Fraction())
            money=units(f.net)-units(ref.net)
            cut=money-units(a.net)-units(tail)
            excess=units(f.X)
            for key,flag,value in [("net","positive",money),("clean","clean_positive",cut),("X","X_positive",excess)]:
                require(float(value)==obj[key] and int(value>0)-int(value<0)==obj[flag],"clean earnings")
            rows.append(dict(p=p,part=part,**obj,discarded=len(a),forced=fsum(a.net),carry=fsum(tail)))
    return pd.DataFrame(rows)
