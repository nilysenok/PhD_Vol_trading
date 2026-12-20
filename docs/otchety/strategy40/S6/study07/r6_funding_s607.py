"""Reconcile disclosed prices of capital, commissions, and funding of submitted orders."""
from decimal import Decimal as D
from peer6_totals_s607 import NAMES,BOTH,TICKERS,integer,require,matching,total,one

FEE=D("0.0005")
SIZE=1+FEE
MONEY=("gn","gi","b","dv","rf","fee","net","xs")
PARTS=("R",*BOTH)


def settlement(r,same,units=1):
    for k in MONEY:
        require(D(r[k]).is_finite(),"missing settlement")
    gross=sum(D(r[k]) for k in ("gn","gi","b","dv"))
    same(gross-D(r["fee"]),r["net"],units)
    same(D(r["net"])-D(r["xs"]),r["rf"],units)
    return gross


def group(r,same):
    n=integer(r["buys"])
    m=integer(r["closed"],0,n)
    sides=integer(r["sides"])
    require(sides==n+m,"charged sides")
    gross=settlement(r,same)
    same(r["fee"],sides*FEE/17)
    same(r["stress1"],D(r["xs"])-D(sides)/170000)
    same(r["stress5"],D(r["xs"])-D(sides)*5/170000)
    if n:
        same(D(r["unit"])*n/170000,gross)
        same(r["paid"],D(5)*sides/n,10000)
        same(D(r["hurdle"])*n/170000,D(r["fee"])+D(r["rf"]))
        same(D(r["breakeven"])*sides/170000,gross-D(r["rf"]))
    else:
        require(not any(r[k] for k in ("paid","hurdle","unit","breakeven")),"missing denominators")
        for k in MONEY:
            same(r[k],0)
    if "daily_net" in r:
        settlement({k:r["daily_"+k] for k in MONEY},same)
    return n,m


def count_moves(data,p,part):
    moves=matching(data["time"],path=p)
    return [r for r in moves if part=="R" or r["part"]==part]


def reserve(line,orders,all_entries,marked_net,same):
    selected=integer(line["requests"])
    decisions=integer(line["decisions"],0,selected)
    negative=integer(line["negative"],0,decisions)
    require(selected==total(orders,"selected") and bool(selected)==bool(decisions),"reservation count")
    fills=total(orders,"filled")
    require(fills==integer(all_entries["buys"])<=selected,"bought among requested")
    if decisions:
        lowest=D(line["lowest"])
        require(lowest.is_finite() and (lowest<0)==(negative>0),"cash sign")
        same(max(D(),-lowest),line["deficit"])
    else:
        require(line["lowest"]==line["deficit"]=="","empty order book")
    if line["part"]=="R":
        open_buys=integer(line["marked"])
        pending=integer(line["pending"])
        require(open_buys==total(orders,"unclosed")==fills-integer(all_entries["closed"]),"still open")
        require(pending==sum(integer(x["selected"]) for x in orders if x["own"]=="pending")
                and fills+pending<=selected,"held orders")
        # No proceeds from an unclosed trade. Its mark is removed before reconciling free cash.
        expected=1+D(all_entries["net"])-(marked_net+SIZE*(pending+open_buys))/17
        same(line["final"],expected)
    else:
        require(not any(line[k] for k in ("pending","marked","final")),"no terminal cash by part")
    return dict(requests=selected,fills=int(fills),unfilled=selected-int(fills),
                decisions=decisions,negative=negative,deficit=line["deficit"])


def allocation(yearly,quarterly,same):
    """Preserve ticker-level amounts even when opposing shifts cancel at portfolio level."""
    from collections import defaultdict
    keys={(t,str(y)) for t in TICKERS for y in range(2015,2022)}
    annual={(r["t"],r["year"]):r for r in yearly}
    require(len(annual)==len(yearly) and set(annual)==keys,"annual keys")
    index=defaultdict(list)
    unique=set()
    for row in quarterly:
        period=row["quarter"]
        key=(row["t"],period[:4])
        item=(row["t"],period)
        require(key in keys and period[4:] in ("Q1","Q2","Q3","Q4") and
                item not in unique,"quarter keys")
        unique.add(item)
        index[key].append(row)
    require(set(index)==keys,"funding calendar")
    for key,parts in index.items():
        for k in (*MONEY,"exp","u","buy","sell"):
            same(total(parts,k),annual[key][k])
        for r in [annual[key],*parts]:
            same(r["u"],D(r["buy"])+D(r["sell"]))
            same(r["fee"],D(r["u"])*FEE)


def commission(baseline,r,same):
    for k in ("net","fee","rf","xs","u"):
        same(baseline[k],r[k])
    u=integer(r["u"])
    same(r["fee"],D(u)*FEE)
    same(r["gross"],D(r["net"])+D(r["fee"]))
    same(r["xs"],D(r["net"])-D(r["rf"]))
    if u:
        require(bool(r["limit"]),"fee limit missing")
        same((D(r["limit"])-FEE)*u,r["xs"])
    else:
        require(r["limit"]=="","limit without turnover")


def ledger(data,same):
    balances={}
    for i,p in enumerate(NAMES):
        entries=matching(data["amounts"],path=p)
        totals=one(entries,group="all",part="R")
        ledger=matching(data["days"],p=p)
        all_days=one(ledger,field="all")
        cost=one(data["C"],i=i,period="R")
        commission(all_days,cost,same)
        trades=matching(data["trades"],p=p,field="all")
        require(len(trades)==int(D(totals["buys"])>0),"empty trades")
        require(total(trades,"n")==D(totals["buys"])==D(all_days["buy"]) and
                D(totals["closed"])==D(all_days["sell"]),"orders and trades")
        for k in ("net","fee","xs","gross"):
            same(total(trades,k),cost[k])
        for pct in (1,5,10):
            rank=one(data["S"],i=i,p=pct)
            same(D(rank["k"])+D(rank["top"]),cost["net"])
            same(D(rank["k"])/17,one(data["ranked"],path=p,part="R")["K"+str(pct)])
            if pct==5:
                same(rank["k"],total(trades,"k"))
        marks=matching(data["trades"],p=p,field="mark",key="True")
        require(len(marks)<=1 and total(marks,"n")==D(totals["buys"])-D(totals["closed"]),"marked n")
        marked=total(marks,"net")
        for r in entries:
            group(r,same)
        for part in PARTS:
            periods=matching(entries,part=part)
            acc=one(periods,group="all")
            row=all_days if part=="R" else one(ledger,field="part",key=part)
            rank=one(data["ranked"],path=p,part=part)
            same(total(matching(data["clock"],path=p,part=part),"sides")*FEE,row["fee"])
            sel=matching(periods,group="DAY")+matching(periods,group="NIGHT")
            for k in MONEY:
                same(D(row[k])/17,acc["daily_"+k])
                same(D(row[k])/17,rank[k])
                for pref in ("","daily_"):
                    same(total(sel,pref+k),acc[pref+k])
                if part=="R":
                    same(acc[k],acc["daily_"+k])
            same(row["fee"],(D(row["buy"])+D(row["sell"]))*FEE)
            orders=count_moves(data,p,part)
            x=one(data["reservation"],path=p,part=part)
            balances[p,part]=reserve(x,orders,acc,marked,same)
            if part!="R":
                y=matching(data["sales"],path=p,part=part)
                for sale in y:
                    group(sale,same)
                for key in ("buys","sides",*MONEY):
                    same(total(y,key),one(periods,group="DAY")[key])
                    same(total(matching(y,sale="prompt"),key),one(periods,group="prompt")[key])
        for k in MONEY:
            same(D(totals[k]),sum(D(one(entries,group="all",part=t)[k]) for t in BOTH))
        for k in ("requests","fills","unfilled","negative","decisions"):
            require(balances[p,"R"][k]==sum(balances[p,t][k] for t in BOTH),"reserve partition")
        allocation(matching(data["ticker_year"],p=p),matching(data["ticker_quarter"],p=p),same)
        for row in ledger:
            settlement(row,same)
            same(row["fee"],FEE*D(row["u"]))
        for field in ("year","t","month","period","quarter","regime","vol","liq","phase","losses","part"):
            subset=matching(ledger,field=field)
            require(total(subset,"n")==D(all_days["n"]),"financial calendar")
            for k in (*MONEY,"exp","buy","sell","u"):
                same(total(subset,k),all_days[k])
            if field in ("year","quarter"):
                items=matching(data["ticker_"+field],p=p)
                require(len(items)==17*len(subset),"ticker calendar")
                for piece in subset:
                    members=matching(items,**{field:piece["key"]})
                    require(len(members)==len({r["t"] for r in members})==17,"per-period ticker count")
                    for r in members:
                        settlement(r,same)
                    for k in (*MONEY,"exp","u","buy","sell"):
                        same(total(members,k),piece[k])
                    if field=="year":
                        y=one(data["C"],i=i,period=piece["key"])
                        commission(piece,y,same)
    return balances
