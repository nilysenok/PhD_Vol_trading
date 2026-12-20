"""One static reading permit. Only the five listed S5 drafts."""
from pathlib import Path
from datetime import datetime, timezone
from hashlib import sha256
import subprocess
import json
import os

ROOT = Path(__file__).resolve().parent
BASE = "docs/otchety/strategy40/S5/"
PINS = {
    "DRAFT": ("2c1c7609e","46e793eccd31ab28a0e0b20d0e729e995ec9f40719ed52abf20fae0488a89652"),
    "COMPARE": ("2c1c7609e","e3be387c39c8690f213524590de4174996b56de26e23dcce9dc92af145cd7824"),
    "ECONOMY": ("2c1c7609e","d513d26632d50ba35d8e675f52f7009651a349f4d95db19949d2de51c64f9ff4"),
    "TRIAL": ("2c1c7609e","9d870d91b21ef25a0caf591d5df1433412d4f07258bcd7da788350883dde7d0f"),
    "NOTES": ("65cb2c9c3","53090d1e932bc71e530adc0555e9b50c6f14bf84f78efadf1f07031f6cb1c209")}


def fixed():
    docs = {}
    for key,(rev,pin) in PINS.items():
        name = key+"07.md"
        data = subprocess.check_output(["git","cat-file","blob",rev+":"+BASE+name],cwd=ROOT)
        if sha256(data).hexdigest()!=pin:
            raise ValueError(name)
        docs[key]=data
    return docs


def start():
    with (ROOT/"binding.jsonl").open("x") as f:
        def emit(event,**keys):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**keys)),file=f)
            f.flush()
            os.fsync(f.fileno())
        emit("START",pins=PINS,code=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            docs=fixed()
            info={k:len(v) for k,v in docs.items()}
            emit("PASS",sizes=info)
            print(info)
        except BaseException as e:
            emit("STOP",error=str(e))
            raise


if __name__=="__main__":
    start()
