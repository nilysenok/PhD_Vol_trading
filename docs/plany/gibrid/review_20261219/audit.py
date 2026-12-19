"""Reconcile released DEV summaries only. No forecast, target or selection code."""
import csv
from hashlib import sha256
import io
import json
from math import fsum, log
from pathlib import Path
import sys

ROOT = Path("docs/plany/gibrid")
B = ROOT / "research_strategy_20261217/dev_oracle_budget"
H = ROOT / "individualization_20261217/h152_dev2018_descriptive"
HS = (1, 5, 22)


def check(test, note):
    if not test:
        raise ValueError(note)


def read(path, digest):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, path)
    return data.decode("utf8")


def rows(path, digest):
    return list(csv.DictReader(io.StringIO(read(path, digest))))


def close(a, b):
    check(abs(a - b) < 1e-11, (a, b))


def delta(a, b):
    return tuple(x-y for x, y in zip(a, b))


def vector(r):
    total = float(r["baseline_loss"])
    day = float(r["origin_oracle_gain"])
    rest = float(r["origin_oracle_loss"])
    close(total, day + rest)
    close(day, float(r["target_date_oracle_gain"]))
    return total, day, rest


def fmt(v):
    return " | ".join(f"{x:+.6f}" for x in v)


def report(with_groups):
    hb = json.loads(read(H/"RECEIPT.json", "dc931b2cf85e265061d7c3744dfa5e7a2918f9e956861e7e70adced819788d43"))
    bb = json.loads(read(B/"RECEIPT.json", "2fa281c464ab1f2c5705e7fb69d952145393eb7487a40d24b2c8563eb1b48210"))
    check(hb["prior_budget_sha256"] == bb["outputs_sha256"]["summary.csv"], "budget link")
    base = rows(B/"summary.csv", hb["prior_budget_sha256"])
    names = rows(H/"per51.csv", hb["output_sha256"]["per51.csv"])
    summary = rows(H/"summary.csv", hb["output_sha256"]["summary.csv"])
    q = {(int(r["year"]), int(r["h"]), r["baseline"]): vector(r) for r in base}
    check(len(q) == len(base) == 30 and len(names) == 51 and len(summary) == 3, "coverage")
    tickers = {r["ticker"] for r in names}
    check(len(tickers) == 17 and {int(r["h"]) for r in summary} == set(HS), "keys")
    print("### H152 минус L_J в 2018 году\n")
    print("| h | Δ QLIKE | Δ по датам выдачи | Δ остатка | Лучший QLIKE при одной константе на бумагу | Среднее Y/f < 1 | Три наибольших вклада в резерв констант | Доля |")
    print("|---|---:|---:|---:|---:|---:|---|---:|")
    for s in summary:
        h = int(s["h"])
        names_h = [r for r in names if int(r["h"]) == h]
        check(len(names_h) == 17 and {r["ticker"] for r in names_h} == tickers, h)
        check(all(int(r["n"])*17 == int(s["n"]) for r in names_h), "counts")
        loss, day = float(s["m17_qlike"]), float(s["origin_oracle_gain"])
        close(loss, fsum(float(r["qlike"]) for r in names_h)/17)
        gains = {}
        for r in names_h:
            x = float(r["mean_ratio"])
            gains[r["ticker"]] = x-1-log(x)
            close(gains[r["ticker"]], float(r["constant_oracle_gain"]))
        total = fsum(gains.values())
        close(total/17, float(s["name_oracle_gain"]))
        top = sorted(gains, key=gains.get, reverse=True)[:3]
        share = fsum(gains[k] for k in top)/total
        below = sum(float(r["mean_ratio"]) < 1 for r in names_h)
        diff = delta((loss, day, loss-day), q[2018, h, "LJ"])
        close(diff[0], float(s["descriptive_H152_minus_LJ"]))
        print(f"| {h} | {fmt(diff)} | {loss-total/17:.6f} | {below}/17 | {', '.join(top)} | {share:.2%} |")
    print("\n### Изменение отставания от L_J между 2016 и 2018 годами\n")
    print("| Модель | h | ΔΔ QLIKE | ΔΔ по датам выдачи | ΔΔ остатка |")
    print("|---|---:|---:|---:|---:|")
    for model in ("A841", "L841", "S841", "K841"):
        for h in HS:
            a, b = [delta(q[y, h, model], q[y, h, "LJ"]) for y in (2016, 2018)]
            print(f"| {model} | {h} | {fmt(delta(b, a))} |")
    if with_groups:
        groups = rows(B/"groups.csv", bb["outputs_sha256"]["groups.csv"])
        episodes(groups, base, names)


def episodes(groups, base, names):
    index = {}
    for r in groups:
        key = (r["key"], r["baseline"], r["partition"])
        block = index.setdefault(key, {})
        check(r["group"] not in block, key)
        block[r["group"]] = float(r["baseline_loss"])
    for s in base:
        for part in ("overall", "name", "origin", "target_date"):
            close(fsum(index[s["key"], s["baseline"], part].values()), float(s["baseline_loss"]))
    print("\n### Вклад дат цели в 2018 году, исходные веса\n")
    print("| Модель минус L_J | h | Разность | 9 апреля | Остальные даты | Пять наибольших ухудшений | Вне этих пяти | Дней с ухудшением |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in ("A841", "S841"):
        for h in HS:
            key = f"T2019_2018_{h}"
            a, b = [index[key, m, "target_date"] for m in (model, "LJ")]
            check(a.keys() == b.keys(), "unaligned days")
            diff = {k: a[k]-b[k] for k in a}
            april = diff["2018-04-09"]
            top = fsum(sorted(diff.values(), reverse=True)[:5])
            total = fsum(diff.values())
            worse = sum(x > 0 for x in diff.values())
            print(f"| {model} | {h} | {fmt((total, april, total-april, top, total-top))} | {worse}/{len(diff)} |")
    print("\n### Среднее Y/f по 17 бумагам за 9 апреля 2018 года\n")
    print("| h | L_J | A841 | S841 |")
    print("|---|---:|---:|---:|")
    for h in HS:
        ratios = []
        for model in ("LJ", "A841", "S841"):
            r, = [v for v in groups if v["key"] == f"T2019_2018_{h}" and v["baseline"] == model
                  and v["partition"] == "target_date" and v["group"] == "2018-04-09"]
            check(int(r["cells"]) == 17, "April coverage")
            ratios.append(float(r["A"])/float(r["W"]))
        print(f"| {h} | " + " | ".join(f"{x:.3f}" for x in ratios) + " |")
    print("\n### Вклад бумаг в разрыв H152 минус L_J в 2018 году\n")
    print("| h | Хуже | Разность | Три наибольших ухудшения | Их вклад | Остальные 14 | Три наибольших улучшения | Их вклад | Остальные 14 |")
    print("|---|---:|---:|---|---:|---:|---|---:|---:|")
    for h in HS:
        lj = index[f"T2019_2018_{h}", "LJ", "name"]
        d = {r["ticker"]: float(r["qlike"])/17-lj[r["ticker"]] for r in names if int(r["h"]) == h}
        check(d.keys() == lj.keys(), "unaligned names")
        total = fsum(d.values())
        top = sorted(d, key=d.get, reverse=True)[:3]
        cost = fsum(d[k] for k in top)
        best = sorted(d, key=d.get)[:3]
        gain = fsum(d[k] for k in best)
        print(f"| {h} | {sum(x>0 for x in d.values())}/17 | {total:+.6f} | {', '.join(top)} | {cost:+.6f} | {total-cost:+.6f} | "
              f"{', '.join(best)} | {gain:+.6f} | {total-gain:+.6f} |")


if __name__ == "__main__":
    check(sys.argv[1:] in ([], ["--groups"]), "usage: audit.py [--groups]")
    report(bool(sys.argv[1:]))
