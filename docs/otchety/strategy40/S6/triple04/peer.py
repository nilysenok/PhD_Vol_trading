"""Static check. Only three named texts. No look-through to their sources."""
from datetime import datetime, timezone
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import os

HOME = Path(__file__).resolve().parent
BASE = "docs/otchety/strategy40/"
PINS = {
    "S5/TRIPLE04.md":("02becf386","59749e0e02c104be1f2434c84c62714c3226edb033f73c48cd736fd0aa3a29a0"),
    "S6/JOINT06.md":("e57dfcbe9","1f6e1f457b4bece60bcfe22632065fd0cfd7fc20d592bba634dcf22529f7cf38"),
    "S6/peer506/RESULT.md":("fa17369de","50835c19135664775995bc6c76b5b8c037491e0f999ba1e03e8d5f3d6709120c")}


def load():
    fixed={}
    for path,(commit,pin) in PINS.items():
        raw=subprocess.check_output(["git","cat-file","blob",commit+":"+BASE+path],cwd=HOME)
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(path)
        fixed[path]=raw
    return fixed


def tables(raw):
    out=[]
    fresh=True
    for line in raw.decode().splitlines():
        if line.startswith("|"):
            cells=[s.strip() for s in line.strip("|").split("|")]
            if fresh:
                out.append([])
                fresh=False
            if not all(not s.strip(" :-") for s in cells):
                out[-1].append(cells)
        else:
            fresh=True
    return out


if __name__=="__main__":
    with (HOME/"peer01.jsonl").open("x",encoding="utf-8") as f:
        def emit(key,**detail):
            print(json.dumps(dict(event=key,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **detail),ensure_ascii=False),file=f)
            f.flush()
            os.fsync(f.fileno())
        emit("START",pins=PINS,code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            docs=load()
            block={k:tables(raw) for k,raw in docs.items()}
            emit("PASS",printed=block,table_rows={k:[len(r)-1 for r in t] for k,t in block.items()})
            print(docs["S5/TRIPLE04.md"].decode())
            for s,t in block.items():
                print(s,[len(r)-1 for r in t])
        except BaseException as e:
            emit("STOP",reason=str(e))
            raise
