"""One recorded check of two signed peer notes. No market data."""
from pathlib import Path
from hashlib import sha256
import os,json,subprocess

HERE=Path(__file__).resolve().parent
SCHEMA="2e4db1e2f0753bb3a517217638e74a20416cb776cba4dfd5cae2f1f3bb50b73f"
FIXTURES="3920cb657b7046debbf1a95ff396602f00398fef42069b9635d5185bb0f92dd5"
MATRIX="c873e9879a9d9b3ebde257faf245c56dd0e7e18041bcef41ecec979f31efa5ef"
REV="c8f704902"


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
    paths={"FORMAT.md":SCHEMA,"FIXTURES.md":FIXTURES}
    notes=[]
    for name,pin in paths.items():
        path="docs/otchety/strategy40/S5/report05/"+name
        raw=subprocess.check_output(["git","show",REV+":"+path],cwd=HERE.parents[4])
        require(digest(raw)==pin,"note SHA")
        notes.append(raw)
    return b"\n".join(notes)


if __name__=="__main__":
    with (HERE/"schema01.jsonl").open("xb") as file:
        emit(file,"START",schema=SCHEMA,fixtures=FIXTURES,revision=REV,code=digest(Path(__file__).read_bytes()))
        try:
            text=schema().decode()
            print(text)
        except Exception as e:
            emit(file,"ERROR",reason=repr(e))
            raise
        emit(file,"SUCCESS",lines=len(text.splitlines()))
