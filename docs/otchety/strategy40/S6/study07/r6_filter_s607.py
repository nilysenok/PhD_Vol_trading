"""Cross-check observed path counts and entry timing on disclosed summaries only."""
from decimal import Decimal as D
from peer6_totals_s607 import matching,one,integer,total,require,NAMES,BOTH

HEAD="all own ready Q"
TAIL="right free submitted buy sold prompt"
PATH={"A":"upper inside straddle","B":"same_high raised_low","C":"mixed ordered finish"}
STAGES=("right","submitted","buy")
LEG=set(("breakout decision_C14 decision_H1 decision_H2 decision_L1 decision_L2 decision_W early "
         "entry_C14 entry_H1 entry_H2 entry_L1 entry_L2 entry_W entry_gap first late waiting").split())
PARTITIONS=[("above_H1","not_above_H1"),("orient_0","orient_1","orient_2"),
            ("p2_0","p2_1","p2_2","p2_3","p2_4"),("roof_-1","roof_0","roof_1"),("floor_-1","floor_0","floor_1")]


def phases(path):
    center=path.removeprefix("E_")
    return (HEAD+" "+PATH.get(center,"rule")+" "+TAIL).split()


def funnel(path,block,same):
    labels=phases(path)
    require([r["stage"] for r in block]==labels,"filter order")
    for item in block:
        keys=integer(item["n"])
        names=integer(item["papers"],0,17)
        dates=integer(item["dates"],0,keys)
        require(keys<=names*dates and names<=keys,"filter coverage")
    for k in ("n","dates","papers"):
        base=previous=integer(block[0][k])
        for item in block:
            n=integer(item[k],0,previous)
            for tag,count in (("base",base),("share",previous)):
                value=item[tag+"_"+k]
                if count:
                    same(value,D(n)/count)
                else:
                    require(value=="","undefined proportion")
            previous=n


def breakdown(stage,n,rows):
    require(len(rows)==len({r["category"] for r in rows})==31,"event labels")
    for item in rows:
        count=integer(item["n"],0,n)
        dates=integer(item["dates"],0,count)
        names=integer(item["papers"],0,min(17,count))
        require(count<=dates*names and item["stage"]==stage,"event range")
    for tags in PARTITIONS:
        require(sum(integer(one(rows,category=k)["n"]) for k in tags)==n,"exhaustive events")


def waiting(prices,signals,count,same):
    require(len(prices)==len(LEG) and {r["leg"] for r in prices}==LEG,"price legs")
    missing=integer(one(signals,category="no15")["n"],0,count)
    for r in prices:
        n=integer(r["n"],0,count)
        integer(r["positive"],0,n)
        require(n==count-(missing if r["leg"]=="waiting" else 0),"missing waiting interval")
        require(bool(r["sum"])==bool(n) and D(r["sum"] or 0).is_finite(),"entry sums")
    a,b,c=[D(one(prices,leg=k)["sum"] or 0) for k in ("waiting","entry_gap","entry_C14")]
    same(a+b,c)


def verify(data,same):
    for p in NAMES[1:]:
        for part in BOTH:
            key=dict(path=p,part=part)
            block=matching(data["funnel"],**key)
            funnel(p,block,same)
            for stage in STAGES:
                signals=matching(data["events"],stage=stage,**key)
                n=integer(one(block,stage=stage)["n"])
                breakdown(stage,n,signals)
                if stage=="buy":
                    waiting(matching(data["price"],**key),signals,n,same)
    for part in BOTH:
        for stage in ("available","ready","Q","B","BH","BL"):
            block=matching(data["highs"],stage=stage,part=part)
            overall=one(block,ticker="all")
            items=[r for r in block if r["ticker"]!="all"]
            require(len({x["ticker"] for x in items})==len(items),"tied prices per ticker")
            for k in ("n","equal","flat1","flat2","flat_both","repeat1","repeat2","only_flat"):
                require(integer(overall[k])==total(items,k),"highs totals")
            if stage in ("Q","BH","BL","B"):
                r=one(data["funnel"],stage="right",part=part,path=stage)
                require(integer(overall["n"])==integer(r["n"]),"rights")
                if stage in ("BH","B"):
                    require(integer(overall["equal"])==integer(overall["n"]),"equal highs")
