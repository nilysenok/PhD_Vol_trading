"""One more document of the same draft, pinned separately."""
from bind import ROOT, BASE, sha256, subprocess, json, os, datetime, timezone


def once():
    version = "3605b9f24"
    path = BASE+"EXAMPLES07.md"
    pin = "91cfb26f0d5194b2dce89da1563b7ffc98c315050db762777838240cc062c0a3"
    with (ROOT/"extra.jsonl").open("x") as f:
        def emit(key,**detail):
            print(json.dumps(dict(event=key,calls=0,utc=datetime.now(timezone.utc).isoformat(),**detail)),file=f)
            f.flush()
            os.fsync(f.fileno())
        emit("START",version=version,path=path,sha=pin)
        try:
            raw = subprocess.check_output(["git","cat-file","blob",version+":"+path],cwd=ROOT)
            if sha256(raw).hexdigest()!=pin:
                raise ValueError(path)
            emit("PASS",size=len(raw))
            print(raw.decode())
        except BaseException as e:
            emit("STOP",reason=str(e))
            raise


if __name__=="__main__":
    once()
