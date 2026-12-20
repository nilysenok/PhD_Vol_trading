"""One recorded check of S5's synthetic 06 matrix, with no historical path."""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
INPUT = PROJECT / "data/run/strategy40/S5/published506_matrix_01"
RECEIPT = HERE / "matrix01.jsonl"
PIN = "51a170d2fbc97a41aa8d41fdeea9d71a9c0f1f179673515d59c25d710848d78f"
DOCS = {
    "FORMAT": [
        "e466f9203",
        "report06/FORMAT.md",
        "92f84e571e874d743bef5a920e6aa8321008d7817ad544e6f7a6f5f1f31e0183"
    ],
    "FIXTURES": [
        "6ce0e2748",
        "report06/FIXTURES.md",
        "7abf386c50f3ce930107382fa98038a04a58131034927044ff8abb9008b322c5"
    ],
    "SIGNS": [
        "bdec8d07b",
        "study06/SIGNS.md",
        "43d5dcf538441941ffcf07468a4284a3c189f722b173094eaf582aa9fff54ae8"
    ]
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(x, reason):
    if not x:
        raise ValueError(reason)


def own():
    return digest(Path(__file__).read_bytes())


def emit(event, **details):
    row = dict(event=event, calls=0, time=datetime.now(timezone.utc).isoformat(), **details)
    with RECEIPT.open("xb" if event == "START" else "ab") as out:
        out.write((json.dumps(row, sort_keys=True) + "\n").encode())
        out.flush()
        os.fsync(out.fileno())


def open_review():
    start = json.loads(RECEIPT.read_bytes().splitlines()[0])
    require(start["event"] == "START" and start["source"] == own() and start["pin"] == PIN
            and start["docs"] == DOCS and start["tables"] == 38 and start["calls"] == 0, "scope")
    return [json.loads(v)["event"] for v in RECEIPT.read_bytes().splitlines()]


def documents():
    open_review()
    result = {}
    for key, (rev, path, sha) in DOCS.items():
        raw = subprocess.check_output(["git", "show", rev + ":docs/otchety/strategy40/S5/" + path], cwd=PROJECT)
        require(digest(raw) == sha, key)
        result[key] = raw.decode()
    return result


def index():
    open_review()
    path = INPUT.with_suffix(".jsonl")
    require(path.is_file() and not path.is_symlink() and path.resolve() == path, "receipt")
    raw = path.read_bytes()
    require(digest(raw) == PIN, "release")
    return [json.loads(x) for x in raw.splitlines()]


if __name__ == "__main__":
    emit("START", docs=DOCS, path=str(INPUT.relative_to(PROJECT)), source=own(), pin=PIN, tables=38)
    try:
        docs = documents()
        log = index()
        print({k:len(v) for k,v in docs.items()})
        print(len(log), [list(r) for r in (log[0], log[-1])], str(log[-1])[:450])
    except BaseException as e:
        emit("STOP", reason=repr(e))
        raise
