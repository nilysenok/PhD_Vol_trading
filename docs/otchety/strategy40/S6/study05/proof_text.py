"""Reconcile printed tables and predeclared diagnostic splits on signed CSV only."""
import hashlib
import json
from aggregate_s605 import BOTH, D, HERE, published, one, require
from check_totals import matching as sub, total
from report_numbers import tables, show

AUDIT = "f8f4ba62b9c4c2f16f8af1a4835a5b89b574b80e7877ce3da17f1b591bcf8ff2"
FILES = ["REPORT", "CONDITIONS", "PATH", "DETAILS", "REVISION"]


def line(label, values):
    return "| " + " | ".join([label, *values]) + " |"


def gaps(data):
    fields = ("sharpe_ew", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct")
    target = ("2.06", "3.7", "-4.7", "61.4")
    for p in "ABC":
        score = one(data["scores"], p=p, view="primary")
        yield line(p, [show(D(v) - D(score[k]), 4) for k, v in zip(fields, target)])


def path(data):
    for part in BOTH:
        records = sub(data["effects"], name="CG", part=part)
        for flag, text in [("True", "сократилась"), ("False", "выросла")]:
            groups = []
            seen = 0
            for key in ["True/True", "True/False", "False/True", "False/False"]:
                chosen = [r for r in records if r["group"].split("/")[2:5] == [flag, *key.split("/")]]
                n = total(chosen, "n")
                seen += int(n)
                value = total(chosen, "net")
                groups.append(show(n, 0) + (" " + ("+" if value > 0 else "") + show(value, 4) if n else ""))
            source = one(data["signals"], field="width", key="-1" if flag == "True" else "1", part=part)
            require(seen == int(source["bought_CG"]), "size by narrowing")
            yield line(part + " " + text, groups)
    for name in "ABC":
        values = []
        for field in ("no_conflict", "no_confirmation"):
            selected = sub(data["effects"], name=name, group=field)
            for k in ("buys", "net"):
                x = [one(selected, part=p)[k] for p in BOTH]
                values.append("/".join(x if k == "buys" else ["+" + show(v, 4) for v in x]))
        yield line(name, values)


def widths(data):
    names = [("C", "CG"), ("CG", "CF")]
    for a, b in names:
        for part in BOTH:
            for side, label in (("left", "да"), ("right", "нет")):
                group = sub(data["orientation"], a=a, b=b, part=part, orientation="all", side=side)
                seq = [one(group, stage=s) for s in ("before", "kept", "weighted")]
                values = ["/".join(show(r[k], 4) for r in seq) for k in ("old", "new", "delta_X", "delta_Y")]
                yield line(a + "/" + b + " " + part + " " + label, values)


def proof(data):
    raw = (HERE / "audit02.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == AUDIT, "audit signature")
    journal = [json.loads(v) for v in raw.splitlines()]
    require(journal[-1]["event"] == "PASS", "terminal")
    text = {p: (HERE / (p + ".md")).read_text() for p in FILES}
    printed = tables(data)
    signatures = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in printed.items()}
    require(signatures == journal[-2]["printed"], "printed table signatures")
    for k, value in printed.items():
        require(sum(doc.count(value) for doc in text.values()) == 1, k)
    extra = list(gaps(data)) + list(path(data))
    for value in extra:
        require(sum(doc.count(value) for doc in text.values()) == 1, value)
    appendix = (HERE / "VERIFY.md").read_text()
    extra2 = list(widths(data))
    for row in extra2:
        require(appendix.count(row) == 1, row)
    for key in ("gates", "front"):
        name = "frontier" if key == "front" else key
        require(hashlib.sha256((HERE / (name + ".csv")).read_bytes()).hexdigest() == journal[-1][key], name)
    for p, doc in text.items():
        require(hashlib.sha256(doc.encode()).hexdigest() in appendix, p)
    print("PASS", len(printed), len(extra), len(extra2), len(text))


if __name__ == "__main__":
    proof(published())
