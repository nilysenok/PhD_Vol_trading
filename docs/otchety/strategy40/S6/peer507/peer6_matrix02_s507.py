"""One strict schema adapter on the archived matrix contract. The previous STOP stays final."""
from itertools import product
import shutil
import sys
import time
import traceback
import zlib
import matrix_s507 as prev
from model_s507 import BOOKS,YEARS,check,index

BEFORE="d766eceae11874dfad3f37ca5f8f437eb19792f1c32e86d757d94cd803d4fe21"
STOP="b649c5dcb97a39147fe785e36e36c96751d497ff4d1cd18dad67644a71b34975"
RECEIPT=prev.HERE/"matrix02.jsonl"
NEW=("peer6_matrix02_s507.py","test_peer6_matrix02_s507.py","MATRIX02.md")


def adapt(data):
    ids=[u["ticker"] for u in data["units"]]
    check(len(ids)==len(set(ids))==17 and all(type(t) is str and t for t in ids),"17 units")
    rows=data["ticker_year"]
    labels=set(map(str,YEARS))
    check(len(rows)==3094 and all(type(r["year"]) is str and r["year"] in labels for r in rows),
          "ticker_year requires 2015..2021 strings")
    keys=index(rows,("book","t","year"))
    check(set(keys)==set(product(BOOKS,ids,labels)),"raw year keys")
    converted=[dict(r,year=int(r["year"])) for r in rows]
    check([dict(r,year=str(r["year"])) for r in converted]==rows,"year roundtrip")
    return dict(data,ticker_year=converted)


def code():
    pins=prev.sources()
    check(prev.sha(prev.packed(pins))==BEFORE,"14 original files")
    return {**pins,**{name:prev.sha(prev.checked(prev.HERE/name,2**20)) for name in NEW}}


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    check(shutil.disk_usage(prev.HERE).free>prev.RESERVE+prev.LIMIT,"space before START")
    pins=code()
    with RECEIPT.open("xb") as f:
        def emit(event,**items):
            prev.log(f,event,**items)
        start=time.monotonic()
        emit("START",trial="02",mode="matrix",code=pins,texts=prev.TEXTS,manifest=prev.MATRIX,
             limit=prev.LIMIT,reserve=prev.RESERVE,prior=STOP)
        try:
            prev.checked(prev.RECEIPT,prev.LIMIT,STOP)
            rows=adapt(prev.fetch(emit,prev.SRC,prev.TEMP))
            emit("GRID",names=17,books=26,years=list(map(str,YEARS)),rows=len(rows["ticker_year"]))
            result=prev.verify(rows)
            check(code()==pins,"source drift")
            check(shutil.disk_usage(prev.HERE).free>prev.RESERVE+prev.LIMIT,"space before SUCCESS")
            emit("SUCCESS",result=result,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:300],
                 context=traceback.format_exc(limit=10)[-2200:],elapsed=time.monotonic()-start)
            raise


if __name__=="__main__":
    check(len(sys.argv)==1,"no inputs permitted")
    run()
