"""Matrix review 02. Preserve exact support ratios apart from shape serialization."""
from fractions import Fraction as Q
import json
import math
import os
from datetime import datetime, timezone
from matrix_source import DOCS, HERE, PIN, digest, documents, require
from matrix_checks import Compare, calendar, one, read, support
from matrix_review import accounting, decisions, masks

PREVIOUS = {
    "matrix01.jsonl": "b354870fa2a08689c76d2b3c23fb8d6c42b5d21b769cf40e73835ca81c7b0673",
    "matrix_checks.py": "92bffe5f4d4fbfd551039973d312e0f99a4f761e90161bfe2069cbd63120deaf",
    "matrix_review.py": "9a00ba1270d0834eeabf3f73d4202246ac90844c7216659c0e3e1eeaf00c3a5a",
    "matrix_source.py": "dfb71aff48b2fbc3ea7d6ae0bfc7970c1563639a24bf38517f13a132ce42fb6a",
}
SIZE = Q(float(Q(2000,2001)))
NONE = ("means","contrasts","prefix","within","contrast","sign","fresh","exact","agreement")


def reconcile(net, amount, target):
    if amount == 0:
        require(net is None and target is None, "estimate for empty side")
        return None, 0
    require(amount > 0 and target is not None, "no target")
    require(type(net) in (float,int) and math.isfinite(net), "nonfinite amount")
    unit = Q(net) / SIZE
    # The independent display average has already been weighted and serialized as binary64.
    distance = abs(unit - target)
    require(distance <= 16 * Q(math.ulp(float(target))), "weighted shape amount")
    return unit, distance


def normalized(data):
    changes = []
    converted = []
    seen = set()
    for raw in data["shapes"]:
        if not raw["weighted"]:
            converted.append(raw)
            continue
        key = raw["book"],raw["part"],raw["side"]
        require(key not in seen and key[2] in (0,1), "weighted keys")
        seen.add(key)
        info = one(data["support"],book=key[0],part=key[1])
        require(raw["mass"] == raw["net_mass"] == info["weight"], "side mass")
        if not info["weight"]:
            require(all(info[field] is None for field in NONE), "zero weight")
            value = None
        else:
            value = Q(json.loads(info["means"])[key[2]][0])
        converted_net, delta = reconcile(raw["net"],raw["mass"],value)
        changes.append(delta)
        converted.append(dict(raw,net=converted_net))
    expected = {(r["book"],r["part"],side) for r in data["support"] for side in range(2)}
    require(seen==expected, "missing weighted side")
    return dict(data,shapes=converted), max(changes), len(changes)


def main():
    code = {p:digest((HERE/p).read_bytes()) for p in ("matrix02.py","test_matrix02.py")}
    with (HERE/"matrix02.jsonl").open("xb") as file:
        def record(event,**values):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**values)
            file.write((json.dumps(row,sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        record("START",docs=DOCS,pin=PIN,files=38,prior=PREVIOUS,code=code,size=str(SIZE))
        try:
            require({p:digest((HERE/p).read_bytes()) for p in PREVIOUS}==PREVIOUS,"sealed 01")
            documents()
            data=read()
            record("SHA",files=len(data),rows=sum(map(len,data.values())))
            compare=Compare()
            ready=calendar(data)
            display,delta,n=normalized(data)
            record("NOMINAL",sides=n,max_rounding=float(delta))
            counts=support(display,compare)
            record("CONTRASTS",counts=counts,ready=ready)
            cash=accounting(data,compare)
            record("MONEY",cash=cash)
            edges=decisions(data,compare)
            masks(data,compare)
            record("PASS",equalities=compare.n,maximum=compare.maximum,edges=edges)
        except BaseException as e:
            record("STOP",cause=repr(e))
            raise


if __name__ == "__main__":
    main()
