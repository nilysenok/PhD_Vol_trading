"""Fresh smoke trial on pinned generated cash or positive inputs only."""
import re
import sys
import time
from execute_s604 import (require,ROLES,HERE,TEMP,sha,checked_bytes,packed,
                        publish,compare_pair,receipt,generated,journal)


def trial(kind,attempt,context):
    require(kind in ("cash","positive") and re.fullmatch("[0-9]{2}",attempt),"synthetic trial")
    path=TEMP/("S604_test_"+kind+"_"+attempt+".jsonl")
    start=time.monotonic()
    with path.open("xb") as f:
        emit=journal(f)
        emit("START",kind=kind,context=context,history=0)
        try:
            publications={}
            for role in ROLES:
                out=TEMP/("S604_test_"+kind+"_"+attempt+"_"+role)
                grant=dict(synthetic=True,context=context,role=role,kind=kind)
                emit("ROLE",role=role,out=str(out))
                digest=publish(out,kind,role,grant)
                pin,item,ids=receipt(out,role,kind,grant)
                require(pin==digest,"role binding")
                emit("SEALED",role=role,pin=digest,files=len(item["inventory"]),count=len(ids))
                publications[role]=(out,grant,pin)
            compare_pair(kind,publications,emit)
            emit("PASS",elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise
    return path,sha(checked_bytes(path))


if __name__=="__main__":
    code=sha(packed({p.name:sha(checked_bytes(p)) for p in sorted(HERE.glob("*.py"))}))
    print(trial(*sys.argv[1:],context=code))
