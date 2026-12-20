"""One recorded check of the peer S5-04 format note, no other files."""
from pathlib import Path
from hashlib import sha256
import os,json

HERE=Path(__file__).resolve().parent
SCHEMA="f52c3b502a7598adf803814d5b10a15f9b48399385ef693db8af261ca0c67813"
MATRIX="e9d85b427378e1e5bac28510baa031867f489ca8b0ed2251fbef8ed0288ff0ea"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def emit(f,event,**values):
    f.write((json.dumps(dict(event=event,calls=0,**values),allow_nan=False,sort_keys=True)+"\n").encode())
    f.flush()
    os.fsync(f.fileno())


def digest(data):
    return sha256(data).hexdigest()


def schema():
    p=HERE.parents[1]/"S5/report04/FORMAT.md"
    require(p==p.resolve(),"schema path")
    raw=p.read_bytes()
    require(digest(raw)==SCHEMA,"schema SHA")
    return raw


if __name__=="__main__":
    with (HERE/"schema01.jsonl").open("xb") as file:
        emit(file,"START",schema=SCHEMA,code=digest(Path(__file__).read_bytes()))
        try:
            text=schema().decode()
            print(text)
        except Exception as e:
            emit(file,"ERROR",reason=repr(e))
            raise
        emit(file,"SUCCESS",lines=len(text.splitlines()))
