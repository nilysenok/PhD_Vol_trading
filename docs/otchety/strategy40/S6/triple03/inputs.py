"""One recorded check of the two written cross-reviews by S5 and the coordinator."""
from pathlib import Path
import json,os,subprocess
from hashlib import sha256
HERE=Path(__file__).resolve().parent
PINS={
    "TRIPLE03_AUDIT.md":("1a6d78e69","86d2fe4b6f8f697d915dbc4de36592e7f3e3fdf10546717676278534281e77aa"),
    "S5/JOINT05.md":("a421d9f5e","1fba20deeb24bb930d52b9c1f019095bbb34a4579050cdcf0bfc0b4158909009")}


def read():
    with (HERE/"external01.jsonl").open("xb") as f:
        def emit(event,**values):
            f.write((json.dumps(dict(event=event,calls=0,**values),sort_keys=True)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        emit("START",sources=PINS,code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            texts={}
            for name,(rev,pin) in PINS.items():
                k=rev+":docs/otchety/strategy40/"+name
                raw=subprocess.check_output(["git","cat-file","blob",k],cwd=HERE)
                if sha256(raw).hexdigest()!=pin:
                    raise ValueError(name)
                texts[name]=raw.decode()
            emit("PASS",lines={n:len(v.splitlines()) for n,v in texts.items()})
            print(*texts.values(),sep="\n")
        except Exception as e:
            emit("STOP",error=repr(e))
            raise


if __name__=="__main__":
    read()
