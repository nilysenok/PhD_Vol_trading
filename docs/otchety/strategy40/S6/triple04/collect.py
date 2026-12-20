"""One sealed review of 22 predeclared tables, three reports and the frozen frontier."""
import csv
import hashlib
import io
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from measures import review, require

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREFIX = "docs/otchety/strategy40/S6/"
FILES = ("days", "scores", "S", "V", "P", "pairs")
EXTRA = ("amounts", "evening", "replacement", "O")
PINS = {
    "04": ("a4c2e088a", "dd2ff607975e9c1eaad08bf872c14c6d9282228b2a36f5afc15bf8c9e4ba86b7", 29,
           "aa124037a", "062628d24b774c740f294acc957082f9b8bf01dafa15909bf5199ab231a5ef39"),
    "05": ("98d87d9d3", "8dc7bf12979bcfca3829e6db2b285bc22be2c6f600f699315683f9b394d94cee", 30,
           "ef16a2532", "652eea90bb69db739fe4404cbd7b1d102f146711c79515a0bdef9f24374cfb45"),
    "06": ("4a8684c7fc8369b73b53969e7850880fd8f190db", "ececb059b19f3558e2f063955228881e7037642fbe02c57b9d1d81179f897371", 39,
           "1d12f29a3", "1d5b6846ac69bc2d7a699cdd52e74b1895ca924c21fe2452d5ef597db03fd0fa")}
FRONT = ("20a352174", "bfc84e77bf78aef828def34676a4f7cce3f4ba0a9722d22a5408dd14afd1e989")
METHOD = ("collect.py", "measures.py", "test_review.py", "METHOD.md")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def signed(path, version, digest):
    current = BASE / path
    require(current.resolve() == current and current.is_file(), path)
    raw = current.read_bytes()
    require(sha(raw) == digest, "copy " + path)
    require(git("cat-file", "blob", version + ":" + PREFIX + path) == raw, "git " + path)
    return raw


def decode(raw, n):
    source = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    fields = source.fieldnames
    require(fields and len(fields) == len(set(fields)), "header")
    rows = list(source)
    require(len(rows) == n and all(None not in r and None not in r.values() for r in rows), "size")
    return rows


def manifest(rev, text):
    start, end = map(json.loads, text.splitlines())
    require(start["event"] == "START" and end["event"] == "SUCCESS"
            and start["calls"] == end["calls"] == 0 and len(end["files"]) == PINS[rev][2], "publication")
    chosen = FILES + (EXTRA if rev == "06" else ())
    return {f: end["files"][f] for f in chosen}


def main():
    commit = git("rev-parse", "HEAD").decode().strip()
    code = {}
    for name in METHOD:
        path = "triple04/" + name
        code[name] = sha(signed(path, commit, sha((BASE/path).read_bytes())))
    with (HERE/"inputs01.jsonl").open("x", encoding="utf-8") as log:
        def emit(event, **details):
            row = dict(event=event, calls=0, utc=datetime.now(timezone.utc).isoformat(), **details)
            log.write(json.dumps(row, ensure_ascii=False, default=str, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
        emit("START", code=code, commit=commit, pins=PINS, frontier=FRONT, names=FILES, extra06=EXTRA,
             count=[9743,11287], N=21030)
        try:
            files, tables, docs = {}, {}, {}
            for rev, (version,pin,_,report,proof) in PINS.items():
                stem = "study" + rev + "/"
                files[rev] = manifest(rev, signed(stem+"summary01.jsonl", version, pin))
                docs[rev] = signed(stem+"REPORT.md", report, proof)
                tables[rev] = {k: signed(stem+"tables/"+k+".csv", version, v["sha"])
                               for k,v in files[rev].items()}
            frontier = signed("study06/frontier.csv", *FRONT)
            require(sum(map(len, files.values())) == 22, "scope")
            panels = {s: {k: decode(raw, files[s][k]["rows"]) for k,raw in t.items()} for s,t in tables.items()}
            rows = sum(len(group) for t in panels.values() for group in t.values())
            edge = decode(frontier, 63)
            emit("VERIFIED", tables=files, rows=rows, reports={r:len(d) for r,d in docs.items()}, frontier=63)
            output = review(panels, edge)
            for s,raw in docs.items():
                text = raw.decode("utf-8").splitlines()
                print(s, "\n".join(x for x in text if x and not x.startswith("|"))[:3100])
            emit("PASS", **output)
            print("PASS", rows, output["checks"], output["error"])
        except BaseException as e:
            emit("STOP", reason=type(e).__name__ + " " + str(e))
            raise


if __name__ == "__main__":
    main()
