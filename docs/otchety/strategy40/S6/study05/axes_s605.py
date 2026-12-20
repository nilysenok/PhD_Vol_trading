"""Coverage of every omission, with the original dates, parts and both grid sizes."""
import pandas as pd
from screen_s605 import PAIRS,PARTS,require,SYMBOLS


def changes(family,total):
    rows,grids=[],[]
    for key,line in family["rows"].items():
        prefix,pair,part,metric=key.split(":")
        require(prefix=="S6-05" and part in PARTS and metric in ("X","K"),"contrast")
        a,b=pair.split("~")
        require((a,b) in PAIRS and line["active"]==[x-2015 for x in PARTS[part]],"pair")
        key_fields=dict(a=a,b=b,part=part,metric=metric)
        for side,labels in (("Y",list(range(2015,2022))),("P",SYMBOLS)):
            axis=line[side]
            indexes=axis["changes"]
            require(len(set(indexes))==len(indexes) and all(type(i) is int and 0<=i<len(labels)
                    and (side!="Y" or labels[i] in PARTS[part]) for i in indexes),"omissions")
            for i,label in enumerate(labels):
                active=side!="Y" or label in PARTS[part]
                require(active or axis["values"][i]==0.,"inactive")
                rows.append(dict(**key_fields,axis=side,key=str(label),active=active,change=i in indexes,
                                 original=axis["total"],effect=axis["values"][i],remainder=axis["drop"][i]))
        for tag,l in (("B7",128),("B4",16)):
            grid=family["grids"][tag]
            test=grid["rows"][key]
            require(grid["L"]==l==len(test["U"]) and 1<=test["n"]<=test["nmax"]<=l,"grid")
            for index,u in enumerate(test["U"]):
                chosen=grid["winners"][index]
                grids.append(dict(**key_fields,grid=tag,L=l,N=total,mask=index,U=u,D=test["D"],
                             winner=chosen,win_U=grid["rows"][chosen]["U"][index],win_D=grid["rows"][chosen]["D"],
                             T=u/test["D"]**.5 if test["D"] else None,
                             corrected=min(l,total*test["n"]) if total else None,
                             **{k:test[k] for k in ("n","nmax","holm")}))
    require(len(rows)==1824 and len(grids)==10944 and sum(not r["active"] for r in rows)==266,"dimensions")
    return pd.DataFrame(rows),pd.DataFrame(grids)
