"""One artificial peer verification after both retained stops. Only the 44 signed summaries."""
import sys
import shutil
import time
import traceback
import zlib
import matrix_s507 as prev
import peer6_matrix02_s507 as grid
from model_s507 import check
from peer6_stage_s507 import review

PREVIOUS="b53f0cd8e8a329512b5a8e5a740d4b473ab2af47e52e6cfcec3740120ae0bd2b"
STOP="4628a1aa49923ff742bde9e3606de6900d60c611d585e45c13901db912dca4db"
RECEIPT=prev.HERE/"matrix03.jsonl"
NEW=("peer6_stage_s507.py","peer6_matrix03_s507.py","test_peer6_stage_s507.py","MATRIX03.md")


def code():
    pins=grid.code()
    check(prev.sha(prev.packed(pins))==PREVIOUS,"17 original files")
    return {**pins,**{name:prev.sha(prev.checked(prev.HERE/name,2**20)) for name in NEW}}


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    check(shutil.disk_usage(prev.HERE).free>prev.RESERVE+prev.LIMIT,"space before START")
    pins=code()
    with RECEIPT.open("xb") as f:
        def emit(event,**items):
            prev.log(f,event,**items)
        start=time.monotonic()
        emit("START",trial="03",mode="matrix",code=pins,texts=prev.TEXTS,manifest=prev.MATRIX,
             limit=prev.LIMIT,reserve=prev.RESERVE,prior=[grid.STOP,STOP])
        try:
            prev.checked(prev.RECEIPT,prev.LIMIT,grid.STOP)
            prev.checked(grid.RECEIPT,prev.LIMIT,STOP)
            rows=grid.adapt(prev.fetch(emit,prev.SRC,prev.TEMP))
            emit("GRID",names=17,books=26,years=list(map(str,grid.YEARS)),rows=len(rows["ticker_year"]))
            result=review(rows)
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
