"""One header-only diagnosis of 35 signed Git objects. Do not decode table bodies."""
from published505 import read,HERE,decode,digest,emit,setup,receipt,blob,KEYS,require,TRIAL,COUNT

REV="106b57b1cfb699c418615d9d47ec5b8d9a8885b5"
SHA="1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104"
STOP="5a9d2f71251196d1aec66285c76c138901d2459a0861b79671caa99888596a1c"


def signature():
    pins,known=setup()
    require(digest(read(HERE/"result01.jsonl"))==STOP,"failure pin")
    require(decode(read(HERE/"public505.json"))==dict(attempt="01",commit=REV,sha=SHA,count=COUNT),"publication")
    return dict(stop=STOP,method=pins,code=digest(read(HERE/"shape505.py")),trial=TRIAL,
                commit=REV,receipt=SHA,keys=sorted(KEYS)),known


def difference(old,new):
    require(len(old)==len(set(old)) and len(new)==len(set(new)) and
            all(type(k)==str and k for k in old+new),"columns")
    return dict(absent=sorted(set(old)-set(new)),added=sorted(set(new)-set(old)),
                same_order=[k for k in old if k in new]==[k for k in new if k in old],actual=new)


def run():
    pins,known=signature()
    with (HERE/"shape01.jsonl").open("xb") as file:
        emit(file,"START",**pins)
        try:
            raw=blob(REV)
            receipt(raw,SHA)
            _,end=map(decode,raw.splitlines())
            differences={}
            total=0
            for key,ref in sorted(end["files"].items()):
                body=blob(REV,key)
                require(len(body)==ref["bytes"] and digest(body)==ref["sha"],"table SHA "+key)
                line=body[:body.index(b"\n")]
                header=decode(line)
                require(set(header)=={"columns","rows"} and header["rows"]==ref["rows"],"header")
                columns=header["columns"]
                delta=difference(known[key]["columns"],columns)
                if columns!=known[key]["columns"]:
                    differences[key]=delta
                total+=ref["rows"]
            require((pins,known)==signature(),"code change")
        except Exception as e:
            emit(file,"ERROR",message=repr(e)[:400])
            raise
        emit(file,"COMPARED",different=differences,files=len(KEYS),rows=total)
        print(differences)


if __name__=="__main__":
    run()
