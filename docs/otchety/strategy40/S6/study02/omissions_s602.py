"""One strict projection of saved changes indices. No recomputation of omissions."""
import json
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
import time

HERE=Path(__file__).resolve().parent
TEMP=HERE.parents[4]/"data/run/strategy40/S6"
PLAN="d3d41a47ad54517e0f5be0f3a4fea373fb5ab67397b83651a75404fb688faa5b"
ROLES=("author","independent")
NAME="review/family.json"
ACTIVE={"R1":range(4),"R2":range(4,7)}
ROWS={f"S6-02:{a}~{b}:{part}:{metric}":part for a,own in
      (("A","MA"),("BT","TT"),("BZ","TZ"),("C","RC")) for b in ("ALL","N","REF",own)
      for part in ACTIVE for metric in ("X","K")}
CAP=1024**2
TOKEN=re.compile(rb'"(?:[^"\\]|\\.)*"|[{}\[\],:]|[^\s,{}\[\]:"]+')
TARGET=HERE/"omissions01.jsonl"


def require(ok):
    if not ok:
        raise ValueError("projection mismatch")


def digest(raw):
    return sha256(raw).hexdigest()


def read(path,pin):
    require(path.is_file() and path.resolve()==path and path.stat().st_nlink==1)
    raw=path.read_bytes()
    require(digest(raw)==pin)
    return raw


def object_values(raw):
    """Scan JSON delimiters and key tokens. Never decode unrelated values."""
    tokens=iter(TOKEN.finditer(raw))
    require(next(tokens).group()==b"{")
    part=next(tokens)
    keys=set()
    while part.group()!=b"}":
        key=part.group()
        require(key.startswith(b'"') and key not in keys and next(tokens).group()==b":")
        keys.add(key)
        current=next(tokens)
        begin=current.start()
        stack=[]
        while True:
            tok=current.group()
            if tok in (b"[",b"{"):
                stack.append({b"[":b"]",b"{":b"}"}[tok])
            elif tok in (b"]",b"}"):
                require(stack.pop()==tok)
            if not stack:
                break
            current=next(tokens)
        yield key,raw[begin:current.end()]
        part=next(tokens)
        if part.group()==b"}":
            break
        require(part.group()==b",")
        part=next(tokens)
        require(part.group()!=b"}")
    require(next(tokens,None) is None)


def single(raw,key):
    match,=[v for k,v in object_values(raw) if k==key]
    return match


def project(raw):
    rows={}
    for token,row in object_values(single(raw,b'"rows"')):
        label=json.loads(token)
        require(label in ROWS and label not in rows)
        axes=[]
        for axis,allowed in ((b'"Y"',ACTIVE[ROWS[label]]),(b'"P"',range(17))):
            values=json.loads(single(single(row,axis),b'"changes"'))
            require(type(values) is list and all(type(i) is int and i in allowed for i in values)
                    and len(set(values))==len(values))
            axes.append(values)
        rows[label]=axes
    require(set(rows)==set(ROWS) and len(rows)==64)
    return rows


def compare(a,b):
    require(a==b and set(a)==set(ROWS))
    return {key:dict(Y=len(a[key][0]),Y_active=len(ACTIVE[ROWS[key]]),Y_all=7,
                     P=len(a[key][1]),P_all=17) for key in sorted(ROWS)}


def run():
    plan=json.loads(read(HERE/"plan01.json",PLAN))
    pins={role:plan["files"][role][NAME] for role in ROLES}
    with TARGET.open("xb") as f:
        def emit(event,**fields):
            raw=(json.dumps(dict(event=event,calls=0,utc_ns=time.time_ns(),**fields),
                 allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()
            require(f.tell()+len(raw)<CAP-8192 and f.write(raw)==len(raw))
            f.flush()
            os.fsync(f.fileno())
        emit("START",plan=PLAN,code=digest(Path(__file__).read_bytes()),pins=pins)
        try:
            fd=os.open(HERE,os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            sides=[]
            for role in ROLES:
                path=TEMP/("S602_"+role+"_01")/role/NAME
                sides.append(project(read(path,pins[role])))
            emit("PASS",counts=compare(*sides))
        except BaseException as e:
            emit("ERROR",kind=type(e).__name__)
            raise
    print(digest(TARGET.read_bytes()))


def sample():
    require(TEMP==Path.cwd()/"data/run/strategy40/S6")
    obj={"rows":{k:{"Y":{"changes":[min(ACTIVE[part])]},"P":{"changes":[16,0]},"ignore":[{}]}
                 for k,part in ROWS.items()},"unused":'quote "nested", [nested]'}
    def read_trial():
        return project(json.dumps(obj).encode())
    ref=read_trial()
    require(len(compare(ref,ref))==64)
    fails=0
    for part in ACTIVE:
        key=next(k for k in ROWS if ROWS[k]==part)
        for axis,values in (("Y",[4 if part=="R1" else 3]),("Y",[7]),("P",[0,0]),("P",[17]),
                            ("P",[0.]),("P",[True]),("P",[-1]),("P",[0,16]),("P",None)):
            old=obj["rows"][key][axis]["changes"]
            obj["rows"][key][axis]["changes"]=values
            try:
                compare(ref,read_trial())
            except ValueError:
                fails+=1
            obj["rows"][key][axis]["changes"]=old
    obj["rows"].pop(key)
    try:
        read_trial()
    except ValueError:
        fails+=1
    require(fails==19)
    print("sample PASS",fails)


if __name__=="__main__":
    mode,=sys.argv[1:]
    {"sample":sample,"run":run}[mode]()
