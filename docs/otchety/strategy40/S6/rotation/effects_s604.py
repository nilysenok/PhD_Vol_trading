"""Entry distance, matched sale effect, censorship, and removal of forced overnights."""
from fractions import Fraction
from math import fsum,isfinite,log
import numpy as np
import pandas as pd
from coverage_s604 import ACTIVE,EXITS,group
from screen01 import SYMBOLS,PARTS,require
import binary_s604
import fractions_s604

MIN=pd.Timedelta(minutes=1)
COLUMNS=("path ticker den part source_id entry_bar entered P G delay before remaining after_fee positive "
         "past_high past_close wait_bar wait_high wait_close wait_loss wait_break known opened_through "
         "opened_under spare clean exit_bar sold_at marked net carry over6").split()


def extract(day,feature,plan,raw,role):
    """Use only the wait bar ending at 14:10 and the actual opening price."""
    mechanism=plan[-1]
    d=day.entered.normalize()
    p=float(raw.open.iat[day.entry_bar])
    target=Fraction(feature.M) if mechanism=="A" else Fraction(feature.U)
    a=mechanism=="A"
    b=mechanism=="B"
    high=feature.a_high if a else feature.b_high if b else -1
    close=feature.a_close if a else feature.b_close if b else -1
    i=day.entry_bar-1
    if i<0 or raw.vremya.iat[i]!=d+840*MIN:
        i=-1
    if role=="author":
        through=float(p).as_integer_ratio()
        reached=through[0]*target.denominator>=through[1]*target.numerator
        positive=binary_s604.margin(target,p)>0
        def at_least(value):
            n,den=float(value).as_integer_ratio()
            return n*target.denominator>=den*target.numerator
    else:
        positive=fractions_s604.margin(target,p)>0
        reached=Fraction(p)>=target
        def at_least(value):
            return Fraction(float(value))>=target
    loss=not (a or b)
    under=loss and p<feature.f1
    h=i>=0 and at_least(raw.high.iat[i])
    c=i>=0 and at_least(raw.close.iat[i])
    l=i>=0 and loss and float(raw.low.iat[i])<feature.f1
    broken=i>=0 and loss and float(raw.close.iat[i])<feature.f1
    known=i>=0 and day.entered==d+850*MIN
    spare=known and positive and not (reached or under or l or h) and high<0 and close<0
    delay=log(p/feature.C23)*10000
    before=log(float(target)/feature.C23)*10000
    remaining=log(float(target)/p)*10000
    require(abs(delay+remaining-before)<1.e-8 and not (positive and reached),"entry margin")
    return (p,str(target),delay,before,remaining,remaining-10,positive,high,close,i,h,c,l,broken,known,reached,under,spare)


def evidence(paths,features,ranks,role):
    entries=[]
    index=dict(zip(features.source_id,features.itertuples(index=False)))
    ranks=ranks.loc[ranks.part!="R"].set_index(["path","ticker","vhod"])
    require(ranks.index.is_unique,"campaign keys")
    for p in (*ACTIVE,*(y for x,y in EXITS)):
        tables=paths[p]
        raw={k:g.reset_index(drop=True) for k,g in tables["positions"].groupby("ticker")}
        for rec in tables["campaigns"].itertuples(index=False):
            if rec.session!="DAY":
                continue
            r=index[rec.source_id]
            d=rec.entered.normalize()
            require(d==r.den and r.ticker==rec.ticker,"entry key")
            b=raw[rec.ticker]
            require(b.vremya.iat[rec.entry_bar]==rec.entered and b.bar.iat[rec.entry_bar]==rec.entry_bar,
                    "position start")
            item=ranks.loc[(p,r.ticker,rec.entered)]
            clean=pd.notna(rec.sold_at) and rec.sold_at.normalize()==d
            detail=extract(rec,r,p,b,role)
            entries.append((p,r.ticker,d,item.part,rec.source_id,rec.entry_bar,rec.entered,*detail,clean,
                            rec.exit_bar,rec.sold_at,item.mark,float(item.value),float(item.carry),rec.over6))
    result=pd.DataFrame(entries,columns=COLUMNS)
    require(not result.duplicated(["path","source_id"]).any(),"duplicate treatment")
    return result


def total(values,role):
    values=list(values)
    require(all(map(isfinite,values)),"not finite")
    if role=="author":
        ratios=[float(x).as_integer_ratio() for x in values]
        base=max((d for n,d in ratios),default=1)
        result=Fraction(sum(n*(base//d) for n,d in ratios),base)
    else:
        result=sum((Fraction.from_float(float(x)) for x in reversed(values)),Fraction())
    return float(result),int(result>0)-int(result<0)


def assess(items,role):
    valid=[r for r in items if r[2]]
    value,sign=total((x for row in valid for x in row[3:]),role)
    days=len({r[1] for r in items})
    firms=len({r[0] for r in items})
    return dict(count=len(items),dates=days,papers=firms,eligible=len(valid),
                eligible_dates=len({r[1] for r in valid}),eligible_papers=len({r[0] for r in valid}),
                enough=days>=20 and firms>=5,net=value if valid else None,sign=sign if valid else None)


def omit(rows,years,role):
    material={"all":assess(rows,role)}
    for y in years:
        material[str(y)]=assess([r for r in rows if r[1].year!=y],role)
    for symbol in SYMBOLS:
        material[symbol]=assess([r for r in rows if r[0]!=symbol],role)
    return material


def direct(data,role):
    groups=[]
    stats=dict(margin={},early={})
    for part,years in PARTS.items():
        subset=data[data.part==part]
        for x,h in EXITS:
            narrow={r.source_id:r for r in subset[subset.path==x].itertuples()}
            passive={r.source_id:r for r in subset[subset.path==h].itertuples()}
            spare=[(r.ticker,r.den,r.clean,r.net) for r in narrow.values() if r.spare]
            common=[]
            early=[]
            for key in sorted(narrow.keys()&passive.keys()):
                a,b=narrow[key],passive[key]
                require((a.ticker,a.den,a.entry_bar,a.entered,a.P)==(b.ticker,b.den,b.entry_bar,b.entered,b.P),
                        "common entry")
                common.append((a.ticker,a.den,True,a.net,-b.net))
                require(pd.isna(b.sold_at) or (pd.notna(a.sold_at) and a.sold_at<=b.sold_at),"delayed exit")
                if not (a.marked or b.marked) and a.sold_at<b.sold_at:
                    early.append(common[-1])
            k=x+"_"+part
            stats["margin"][k]=omit(spare,years,role)
            stats["early"][k]=omit(early,years,role)
            for tag,items,control in [("common",common,h),("early",early,h),("spare",spare,"G")]:
                value=assess(items,role)
                groups.append(group(x,control,part,tag,value["dates"],value["papers"],len(items)))
                if tag=="common":
                    stats["early"][k]["prefix"]=value
    require(len(groups)==36 and sum(len(q)-1 for q in stats["margin"].values())==246
            and sum(len(q)-2 for q in stats["early"].values())==246,"extra removals")
    return groups,stats


def earnings(data,panels,role):
    result={}
    for part,years in PARTS.items():
        for p in ACTIVE:
            items=list(data[data.path==p].itertuples())
            def panel(name):
                z=panels[name]
                return z[z.den.dt.year.isin(years)]
            base=panel(p)
            paired=p.startswith("E_")
            debits=list(-panel("REF").net) if paired else []
            discarded=[-r.net for r in items if r.part==part and not r.clean]
            if part=="R2":
                discarded.extend(-r.carry for r in items if r.part=="R1")
            delta=total([*base.net,*debits],role)
            after=total([*base.net,*debits,*discarded],role)
            if not paired:
                direct=fsum(r.net for r in items if r.part==part and r.clean)
                require(abs(direct-after[0])<1e-10,"forced carry reconciliation")
            excess=total(base.X,role)
            result[p+"_"+part]=dict(net=delta[0],positive=delta[1],clean=after[0],
                                    clean_positive=after[1],X=excess[0],X_positive=excess[1])
    return result
