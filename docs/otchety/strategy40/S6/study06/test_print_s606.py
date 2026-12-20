"""Exercise the whole printed presentation with fictional cash-only rows. No files opened."""
from collections import defaultdict
from itertools import combinations
from aggregate_s606 import Index,NAMES,BOTH,CENTERS,PRIMARY
from report_numbers import tables,PAIRS,EXTRA,CONDITIONAL
from test_report_s606 import scenario
from audit_fields import extra


def invented():
    t=defaultdict(list,scenario())
    def add(name,fields,**params):
        t[name].append({**dict.fromkeys(fields.split(),"0"),**{k:str(v) for k,v in params.items()}})
    for r in t["C"]:
        r.update(gross="0",net="0",fee="0",rf="0",limit="",xs="0")
    for r in t["S"]:
        r.update(n="0",k="0",top="0",share="",removed="0")
        t["S_"].extend([dict(r,p="1"),dict(r,p="10")])
    t["S"].extend(t.pop("S_"))
    for i,name in enumerate(NAMES):
        add("loss_counts","n",p=name,dates=7)
        add("days","active",p=name,field="all",n=119)
        for year in range(2015,2022):
            add("days","net xs",p=name,field="year",key=year)
        add("reservation","negative",path=name,part="R",lowest="",deficit="")
        for p in ("R",*BOTH):
            for g in ("all","DAY","NIGHT","prompt"):
                add("amounts","buys closed sides gn gi b dv fee net xs rf stress1 stress5 daily_net daily_xs",
                    part=p,group=g,path=name,unit="",breakeven="",paid="",hurdle="")
            if name.startswith("E_"):
                add("evening","day_buys net_day net_night net_delta xs_day xs_night xs_delta",
                    part=p,path=name,add_net="",add_xs="")
        for p in BOTH:
            for leg in ("closing before_open open_gap first last waiting entry_gap o_g g_u u_k k_r r_last "+
                        " ".join(x+"_"+y for x in ("entry","decision") for y in ("L","U","F","H","W8","P"))).split():
                add("price","n positive",leg=leg,part=p,path=name,sum="")
            if name in CENTERS:
                for stage in ("all","right","submitted","buy","sold","prompt"):
                    add("funnel","n dates papers share_n share_dates share_papers base_n",path=name,part=p,stage=stage)
                for flag in ("no_9 simultaneous_ABC below_L_open fell_later gap j8 H_lt_P H_eq_P H_gt_P "+
                             "g_u late_r below_r moving_k moving_r").split():
                    add("events","n",path=name,part=p,category=flag,stage="buy")
    for p in BOTH:
        for reason in ("all no_market different_prior six_missing current_hole zero zone_flat range_flat "+
                       "prior_not_full weekend_prior pre_session extra_close ready").split():
            add("calendar","n dates papers",part=p,kind="overlap",reason=reason)
        for a,b in PAIRS+EXTRA:
            add("pairs","delta_net delta_X delta_K",part=p,a=a,b=b)
            for k in ("only_a","only_b","common","rank","carry"):
                add("composition","net K",group=k,part=p,a=a,b=b)
            if (a,b) in PAIRS:
                for g,n in (("B7",128),("B4",16)):
                    for field in ("X","K"):
                        add("masks","mask",grid=g,part=p,a=a,b=b,L=n,n=n,nmax=n,holm=n,corrected=n,N=21030,
                            metric=field)
        for a,b in CONDITIONAL:
            kw=dict(a=a,control=b,part=p)
            add("matched","",**kw,m1="",m2="",gross="",fee="",D="",rf="",xs="")
            add("sensitivity","weight left_buys left_dates left_papers right_buys right_dates right_papers",
                **kw,omission="all",original_sign="")
            for s in ("left","right"):
                for g in ("before","kept","weighted"):
                    add("means","buys dates papers",**kw,side=s,stage=g,net="")
                    for v in ("j8","earlier"):
                        add("boundaries","buys dates papers mass",**kw,side=s,stage=g,tag=v,net="")
    for i,j in combinations(range(25),2):
        for p in ("R",*BOTH):
            for field in ("overlap","common"):
                add("P","n loss",part=p,i=i,j=j,field=field)
            add("O","dates tickers keys losses loss_dates loss_i loss_j",part=p,i=i,j=j)
    return {k:Index(t[k]) for k in (*tuple(t),"support","sales","time","hours","morning","replacement",
                                   "strata","omissions")}


def test_presentation():
    t=invented()
    n,worst=extra(t)
    assert n>1000 and not worst
    out=tables(t)
    assert len(out)==35 and all(len(r.splitlines())>=3 for r in out.values())
    assert len(out["pairs"].splitlines())==45 and len(out["breaks"].splitlines())==18


def test_concentration():
    from report_cells import mass_summary,marked
    rows=[dict(ticker=k,weight=str(w)) for k,w in (("x",2),("x",1),("y",1),("z",0))]
    assert mass_summary(rows)==["4","x","75,00","1,60"]
    assert mass_summary([])==["—"]*4
    assert marked([],"before","H_ge_U","buys")=="0"


def test_boundary_mass():
    from report_cells import cells
    t=invented()
    from report_path import clock
    r=next(x for x in t["boundaries"] if x["a"]=="B" and x["stage"]=="weighted")
    r.update(net="1.25",mass="25.5")
    assert "1,250" in cells(t)["earlier"] and "25,50" in clock(t)["breaks"]


def test_columns():
    from report_numbers import books
    t=invented()
    t["scores"][0].update(mera="0.51234",without_best5="1.273456")
    header,_,example,*_=books(t)["scores"].splitlines()
    values=dict(zip(header.split(" | "),example.split(" | ")))
    assert values["W5"]=="1,273456" and values["Мера"]=="0,51234"
