"""Recompute the checks at the boundaries of support, price and payment."""
from decimal import Decimal as D
from aggregate_s604 import one,CENTERS,require,BOTH,ACTIVE


def sign(r,key,field):
    require(bool(r[key])==bool(r[field]),"missingness")
    if r[key]:
        value=D(r[key])
        require(D(r[field])==int(value>0)-int(value<0),"sign")


def support_tests(data,same):
    from check_totals import matching,total,EXPECTED,EXITS,ADDED,NESTED
    direct=data["direct"]
    support=data["support"]
    m=data["matched"]
    omissions=data["omissions"]
    require(len(m)==172 and len(direct)==528 and len(omissions)==100,"sensitivity")
    symbols={r["key"] for r in matching(data["days"],p="REF",field="t")}
    require(len(symbols)==17,"papers")
    for r in support:
        dates,stocks,count=[int(r[k]) for k in ("dates","tickers","keys")]
        require(0<=stocks<=min(17,count) and 0<=dates<=count<=stocks*dates,"coverage counts")
        require(r["status"]==("PASS" if dates>=20 and stocks>=5 else "INSUFFICIENT"),"support status")
    for part in BOTH:
        y=4 if part=="R1" else 3
        years=set(map(str,range(2015,2019) if part=="R1" else range(2019,2022)))
        def verify(rows):
            require(len(rows)==18+y and {r["exclusion"] for r in rows}==symbols|years|{"all"},"omission IDs")
        for a,b in EXPECTED:
            for field in ("X","K"):
                r=one(omissions,a=a,b=b,part=part,metric=field)
                require(int(r["active"])==y,"active years")
                for axis,limit in (("Y",7),("P",17)):
                    indices={int(s) for s in r[axis+"_changed"].split(",") if s}
                    require(len(indices)==int(r[axis]) and indices<=set(range(limit)) and
                            (axis=="P" or all(str(2015+i) in years for i in indices)),"changed sign")
            tags={r["group"] for r in matching(support,center=a,control=b,part=part) if not r["group"].startswith("D_")}
            require(tags==({"both","right","bought_inside","bought_right"} if (a,b) in NESTED else
                           {"common","early"} if (a,b) in EXITS else {"right_day","bought_day"} if
                           (a,b) in ADDED else {"left","right","bought_left","bought_right"}),"group axes")
        for x,h in EXITS:
            income=one(data["clean"],p=x,part=part)
            for key,field in (("net","positive"),("X","X_positive"),("clean","clean_positive")):
                sign(income,key,field)
            def value(book):
                return D(one(data["days"],p=book,field="part",key=part)["net"])
            same(income["net"],value(x)-(value("REF") if x.startswith("E_") else D(0)))
            same(income["clean"],D(income["net"])-D(income["forced"])-D(income["carry"]))
            for mode,group,other in (("early","early",h),("margin","spare","G")):
                tests=matching(direct,part=part,p=x,test=mode)
                prefix=matching(tests,exclusion="prefix")
                require(len(prefix)==int(mode=="early"),"exits")
                verify([r for r in tests if r not in prefix])
                for r in tests:
                    sign(r,"net","sign")
                    require((int(r["eligible"])==0)==(r["net"]=="") and
                            0<=int(r["eligible"])<=int(r["count"]),"censored effects")
                full=one(tests,exclusion="all")
                for k,v in (("count","keys"),("dates","dates"),("papers","tickers")):
                    s=one(support,part=part,center=x,control=other,group=group)
                    require(int(full[k])==int(s[v]),"direct support")
                if mode=="margin":
                    e=matching(data["motion"],p=x,part=part,field="spare",key="True")
                    require(total(e,"n")==D(full["count"]) and total(e,"day_kept")==D(full["eligible"]),
                            "remaining distance")
                    same(total(e,"closed_spare"),full["net"] or 0)
                else:
                    s=matching(data["acceleration"],a=x,b=h,part=part)
                    require(total(s,"n")==D(prefix[0]["count"]) and
                            total(matching(s,observed="True"),"n")==D(full["count"]),"acceleration")
        for a,b in [*CENTERS.items(),("W","Q")]:
            items=matching(m,center=a,part=part)
            verify(items)
            all_rows=one(items,exclusion="all")
            for side in ("left","right"):
                support_row=one(support,center=a,control=b,part=part,group="D_"+side)
                for k,v in (("buys","keys"),("dates","dates"),("papers","tickers")):
                    require(int(support_row[v])==int(all_rows[side+"_"+k]),"D coverage")
            for r in items:
                w=int(r["weight"])
                require(0<=int(r["cells"])<=w and (w==0)==(int(r["cells"])==0),"weights")
                for side in ("left","right"):
                    for key in ("dates","papers","buys"):
                        name=side+"_"+key
                        require(0<=int(r[name])<=int(r["all_"+name])<=int(all_rows["all_"+name]),"counts")
                    require(w<=int(r[side+"_buys"]),"empty side")
                    enough=int(r[side+"_dates"])>=20 and int(r[side+"_papers"])>=5
                    require(str(enough)==r[side+"_enough"],"support")
                if not w:
                    require(not any(r[k] for k in ("m1","m2","sign","D")),"undefined")
                    continue
                same(D(r["m1"])-D(r["m2"]),r["D"])
                sign(r,"D","sign")
                if r["exclusion"]=="all":
                    same(sum(D(r["diff_"+f]) for f in ("gn","gi","b","dv"))-D(r["diff_fee"]),r["diff_net"])
                    same(D(r["diff_net"])-D(r["diff_rf"]),r["diff_xs"])
                    require(abs(D(r["diff_net"])-D(r["D"]))<=D("2e-8"),"matched money")
