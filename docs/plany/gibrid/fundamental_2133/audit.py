"""Независимая сверка опубликованных сводок DEV. Запуск только после RECEIPT.

Входы ограничены подписанными сводками контролей, предыдущей квитанцией
и шестью таблицами выпуска. Маски проверяются по численности. По сводкам
невозможно проверить состав каждой маски, пересчитать ошибки отдельных
прогнозов, активность по именам или воспроизвести 4096 выборок по дням.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from datetime import date
from itertools import product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "deep_842/data_polish2"
PREV = HERE.parent / "waves_1634/results10/RECEIPT.json"
OUT = HERE / "result"
PREV_SHA = "9f476d28e1fbc212fdf8250d24a1195967cd8d7e955cd7f6f46ee91aef3f3e33"
OLD_SHA = "08571bccb8d4011b48693b07cc80613806e0f9dbb7987c82d4626cf37d92901a"
ROUNDS = range(2134, 2144)
YEARS = {"full": "2016", "T2019": "2018"}
QUARTERS = {b: [f"{y}Q{q}" for y in range(2015, int(end)) for q in range(1, 5)]
            for b, end in YEARS.items()}
BLOCKS = [(b, t) for b in YEARS for t in QUARTERS[b] + [YEARS[b]]]
MAIN = (1, 5, 22)
ALL = range(1, 23)
BASES = ("L_J", "XP")
LENGTHS = (5, 22, 44)
EPS = 1e-12
INT = set(("round h n zeros days changed issued active q_ok rmse_ok mae_ok win better "
           "quarters total outer breadth passed better_lj better_days names").split())
TEXT = set(("branch block rule sha256 axis key best_control ticker best_day worst_day "
            "best_name worst_name base best5 best3 worst5 worst3").split())
EMPTY = {"prior", "false_mass", "false_cost", "change_mass"}
METRICS = ("loss", "rmse", "mae")


def check(ok, *message):
    if not ok:
        raise ValueError(message)


def close(x, y, *label):
    check(math.isclose(x, y, rel_tol=0, abs_tol=EPS), *label, x, y)


def signed(path, digest):
    check(not path.is_symlink() and path.is_file(), path)
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, "SHA256", path)
    return data


def receipt():
    last = json.loads(signed(PREV, PREV_SHA))
    check(last["completed"] is True and last["counter_after"] == 299801, "previous release")
    path = OUT / "RECEIPT.json"
    check(not OUT.is_symlink() and not path.is_symlink() and path.is_file(), "no receipt")
    rc = json.loads(path.read_bytes())
    check(rc["completed"] is True and not any(OUT.glob("STOP*")), "not released")
    check(rc["counter_before"] == last["counter_after"] and rc["evaluated"] == 10*18*22
          and rc["counter_after"] == rc["counter_before"] + rc["evaluated"], "exposure")
    check(rc["final_admission"] is False and rc["panels"] == 0, "DEV only")
    for field, cap in [("max_coef", 1e-9), ("max_pred", 1e-10), ("max_metric", 1e-10)]:
        if field in rc:
            check(0 <= rc[field] < cap, field, rc[field])
    return rc


def read(folder, name, hashes):
    filename = name + ".csv"
    raw = signed(folder / filename, hashes[filename])
    table = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    check(table.fieldnames and len(set(table.fieldnames)) == len(table.fieldnames), filename)
    for r in table:
        if name == "groups" and r["axis"] != "ticker":
            continue
        for field, value in r.items():
            check(field and value is not None, filename, table.line_num)
            if value == "" and field in EMPTY:
                r[field] = None
            elif field in INT:
                r[field] = int(value)
            elif field not in TEXT:
                r[field] = float(value)
                check(math.isfinite(r[field]), filename, table.line_num, field)
        yield r


def grid(rows, fields, expected):
    out = {}
    for r in rows:
        k = tuple(r[f] for f in fields.split())
        check(k not in out, "duplicate", fields, k)
        out[k] = r
    want = set(expected)
    check(want == out.keys(), fields, "missing", list(want - out.keys())[:3],
          "unexpected", list(out.keys() - want)[:3])
    return out


def controls():
    index = json.loads(signed(OLD / "QUALITY_RECEIPT.json", OLD_SHA))["outputs_sha256"]
    book = list(read(OLD, "ledger", index))
    rules = tuple(dict.fromkeys(r["rule"] for r in book))
    rivals = tuple(r for r in rules if r != "B")
    check(len(rules) == 26 and len(rivals) == 25, "archive")
    ref = grid(book, "branch block h rule",
               ((b, t, h, p) for b, t in BLOCKS for h, p in product(MAIN, rules)))
    by_name = list(read(OLD, "groups", index))
    names = sorted({r["key"] for r in by_name})
    check(len(names) == 17, names)
    per = grid(by_name, "branch block h rule key",
               ((b, YEARS[b], h, p, i) for b, h, p, i in product(YEARS, MAIN, rules, names)))
    for b, t in BLOCKS:
        for h, p in product(MAIN, rules):
            k = b, t, h
            r, origin = ref[k + (p,)], ref[k + ("B",)]
            check(all(r[f] == origin[f] for f in ("days", "n", "zeros")), "mask", k, p)
            if t == YEARS[b]:
                pieces = [per[k + (p, i)] for i in names]
                check(sum(x["n"] for x in pieces) == r["n"]
                      and all(x["n"] == r["days"] - h for x in pieces), "name masks", k, p)
                close(math.fsum(x["dq"] for x in pieces), r["loss"] - origin["loss"], k, p)
    return ref, per, rivals, names


def tables(hashes, names):
    def source(name):
        return read(OUT, name, hashes)

    def cells(horizons):
        return ((m, b, t, h) for m in ROUNDS for b, t in BLOCKS for h in horizons)

    def annual(*axes):
        return ((m, b, YEARS[b], h, *extra)
                for m, b, h, *extra in product(ROUNDS, YEARS, MAIN, *axes))

    key = "round branch block h"
    return (grid(source("trail"), key, cells(ALL)),
            grid(source("ledger"), key, cells(MAIN)),
            grid(source("tasks"), key + " ticker", annual(names)),
            grid(source("diagnostics"), key, annual()),
            grid(source("stress"), key + " base", annual(BASES)),
            grid(source("decision"), "round branch h", product(ROUNDS, YEARS, MAIN)))


def coverage(trail, ledger, ref):
    for b, t in BLOCKS:
        first = ref[b, t, 1, "B"]
        # На этих срезах из каждого личного календаря уходит один конец
        # за шаг. Исходная сетка 2015Q1 уже содержит пропуски на старте.
        initial = first["n"] + first["zeros"] + 17
        for h in ALL:
            n, zero = (trail[ROUNDS[0], b, t, h][f] for f in ("n", "zeros"))
            check(n > 0 and zero >= 0 and n + zero == initial - 17*h <= 17*first["days"],
                  "dated support", b, t, h, n, zero)
            if h in MAIN:
                old = ref[b, t, h, "B"]
                check((n, zero) == (old["n"], old["zeros"]), "archive support", b, t, h)
            for m in ROUNDS:
                k = m, b, t, h
                r = trail[k]
                check((r["n"], r["zeros"]) == (n, zero), "unequal support", k)
                check(r["loss"] >= 0 and r["rmse"] >= r["mae"] >= 0, "metrics", k)
                if h in MAIN:
                    for f in METRICS + ("n", "zeros"):
                        close(r[f], ledger[k][f], k, f)


def outcomes(ledger, ref, rivals):
    wins = {}
    for k, r in ledger.items():
        _, b, t, h = k
        days = ref[b, t, h, "B"]["days"]
        active, changed = r["active"], r["changed"]
        check(r["issued"] == 17*days and 0 <= active <= 17
              and 22*active <= changed <= days*active + 21*(17-active), "activity", k)
        check(r["prior"] is None, "prior", k)
        fm, fc, cm = r["false_mass"], r["false_cost"], r["change_mass"]
        if t != YEARS[b]:
            check(fm is fc is cm is None, "quarter diagnostics", k)
        else:
            check(0 <= fm <= cm + EPS and 0 <= cm <= 1 + EPS
                  and fc >= 0 and fc + EPS >= r["delta"], "false alarms", k)
            check((changed + r["n"] - r["issued"])/r["n"] - EPS <= cm <= changed/r["n"] + EPS,
                  "changed support", k)
        old = {p: ref[b, t, h, p] for p in rivals}
        winner = min(rivals, key=lambda p: old[p]["loss"])
        check(r["best_control"] == winner, "control", k)
        for f, p in (("vs_xp", "XP"), ("delta", "L_J"), ("gap", winner)):
            close(r[f], r["loss"] - old[p]["loss"], k, f)
        q = r["loss"] + EPS < old[winner]["loss"]
        rm, ma = (all(r[f] <= old[p][f] for p in BASES) for f in ("rmse", "mae"))
        wins[k] = q and rm and ma and active >= 9
        check((q, rm, ma, wins[k]) == tuple(r[f] for f in ("q_ok", "rmse_ok", "mae_ok", "win")),
              "flags", k)
    return wins


def stress_check(k, z, d, calendar, per_name):
    base = z["base"]
    check(0 <= z["days"] <= z["n"] == calendar, "stress days", k, base)
    delta = z["delta"]
    close(delta, fmean(per_name.values()), "stress delta", k, base)
    ordered = sorted(per_name.values())
    close(z["rest3_names"], math.fsum(ordered[3:])/17, k, base, "drop three")
    check(sum(v < -EPS for v in ordered) <= z["names"] <= sum(v < EPS for v in ordered),
          "name signs", k, base)
    check(z["days"] < 5 or z["rest5"] >= delta - EPS, "drop five", k, base)
    for field, scores in (("best3", ordered[:3]), ("worst3", ordered[-3:])):
        names = z[field].split()
        check(len(names) == len(set(names)) == 3, field, k, base)
        for ticker, score in zip(names, scores):
            close(per_name[ticker], score, field, k, base)
    days = z["best5"].split() + z["worst5"].split()
    check(len(z["best5"].split()) == 5 and len(set(days)) == len(days) == 10 and
          all(date.fromisoformat(t).year == int(k[2]) for t in days), "date extrema", k, base)
    if base == "L_J":
        for f in ("delta", "rest5", "rest3_names"):
            close(z[f], d[f], k, f)
        check(z["days"] == d["better_days"] and z["names"] == d["better_lj"], k)
        for f, target, idx in [("best5", "best_day", 0), ("worst5", "worst_day", -1),
                               ("best3", "best_name", 0), ("worst3", "worst_name", -1)]:
            check(z[f].split()[idx] == d[target], k, f)


def simultaneous(stress):
    # max100 — имя столбца прежнего формата. Здесь всего 10 × 2 сравнений.
    for b, h, length in product(YEARS, MAIN, LENGTHS):
        rows = [stress[m, b, YEARS[b], h, base] for m, base in product(ROUNDS, BASES)]
        for r in rows:
            se, point, joint, six = [r[f"{name}_{length}"] for name in ("se", "point", "max100", "six")]
            check(se >= 0 and r["delta"] <= point + EPS and point <= joint + EPS
                  and joint <= six + EPS, "bootstrap", b, h, length)
        scale = f"se_{length}"
        anchor = max(rows, key=lambda x: x[scale])
        for col in (f"max100_{length}", f"six_{length}"):
            factor = ((anchor[col] - anchor["delta"])/anchor[scale] if anchor[scale] else 0)
            for r in rows:
                close(r[col] - r["delta"], r[scale]*factor, b, h, col)


def personal(k, r, tasks, d, stress, per, rivals, names):
    idx = k[1:]
    diff = {base: {} for base in BASES}
    gaps = []
    for i in names:
        x = tasks[k + (i,)]
        book = {p: per[idx + (p, i)] for p in rivals}
        check(x["n"] == book["L_J"]["n"], k, i, "mask")
        # Архив хранит вклады относительно B с весом 1/17.
        best = min(row["dq"] for row in book.values())
        gap = x["delta"] + 17*(book["L_J"]["dq"] - best)
        close(x["gap"], gap, k, i, "gap")
        check(x["better"] == (gap < -EPS), k, i, "personal win")
        gaps.append(gap)
        for base in BASES:
            diff[base][i] = x["delta"] + 17*(book["L_J"]["dq"] - book[base]["dq"])
    breadth = sum(g < -EPS for g in gaps)
    ninth = sorted(gaps)[8]
    check((ninth < -EPS) == (breadth >= 9) and d["breadth"] == breadth, k, "breadth")
    check(d["better_lj"] == sum(x < 0 for x in diff["L_J"].values()), k, "L_J")
    close(fmean(diff["L_J"].values()), r["delta"], k, "mean")
    close(fmean(diff["XP"].values()), r["vs_xp"], k, "vs XP")
    close(d["delta"], r["delta"], k)
    close(d["delta"], d["level"] + d["profile"], k)
    close(d["delta"], math.fsum(d[f] for f in ("low", "middle", "tail")), k)
    size = r["issued"]//17 - k[-1]
    check(-EPS <= d["over_cost"] <= r["false_cost"] + EPS and d["days"] == size, k, "cost")
    lo, hi = d["best_delta"], d["worst_delta"]
    check(size*lo - EPS <= d["delta"] <= size*hi + EPS and
          5*lo - EPS <= d["delta"] - d["rest5"] <= 5*hi + EPS, k, "date bounds")
    for base in BASES:
        stress_check(k, stress[k + (base,)], d, size, diff[base])
    return breadth, ninth


def verdict(rc, ledger, tasks, diag, stress, decision, per, rivals, names, wins):
    count = defaultdict(int)
    report = {}
    for key, row in decision.items():
        m, b, h = key
        k = m, b, YEARS[b], h
        n, gap9 = personal(k, ledger[k], tasks, diag[k], stress, per, rivals, names)
        q = sum(wins[m, b, t, h] for t in QUARTERS[b])
        passed = wins[k] and n >= 9 and q >= {"full": 3, "T2019": 9}[b]
        actual = tuple(row[f] for f in ("quarters", "total", "outer", "breadth", "passed"))
        check(actual == (q, len(QUARTERS[b]), wins[k], n, passed), "decision", key)
        count[m] += int(passed)
        report[key] = (q, int(wins[k]), n, gap9, int(passed))
    ready = [m for m in ROUNDS if count[m] == 6]
    check(sum(count.values()) == rc["passed"] and ready == rc["eligible"], "eligible")
    simultaneous(stress)
    return report


def print_results(report, trail, ledger, stress, ref, details):
    print("DEV 2016 h=1,5,22 и 2018 h=1,5,22. Кварталы/год/широта/разрыв №9/допуск, среднее QLIKE по 22")
    for m in ROUNDS:
        cells = []
        for b in YEARS:
            for h in MAIN:
                q, win, breadth, ninth, passed = report[m, b, h]
                cells.append(f"{q}/{win}/{breadth}/{ninth:+.5g}/{passed}")
            cells.append(f"{fmean(trail[m,b,YEARS[b],h]['loss'] for h in ALL):.8g}")
        print(m, *cells)
    contrasts = {}
    for a, p in ((4, 0), (1, 0), (2, 1), (4, 2), (4, 3)):
        for i in (0, 1):
            u, v = 2134+2*a+i, 2134+2*p+i
            contrasts[f"{u}-{v}"] = [(u, 1), (v, -1)]
    for v in range(2134, 2144, 2):
        contrasts[f"{v+1}-{v}"] = [(v+1, 1), (v, -1)]
    contrasts["(2143-2142)-(2135-2134)"] = [(2143, 1), (2142, -1), (2135, -1), (2134, 1)]
    horizons = "1…22" if details else "1,5,22"
    print(f"ΔQLIKE 2016/2018 по h={horizons} и среднее по 22. Знак * при снижении в обоих годах")
    for label, terms in contrasts.items():
        years = []
        for b in YEARS:
            delta = [math.fsum(w*trail[m, b, YEARS[b], h]["loss"] for m, w in terms) for h in ALL]
            years.append(delta + [fmean(delta)])
        pairs = [f"{x:+.7g}/{y:+.7g}" + ("*" if max(x, y) < 0 else "") for x, y in zip(*years)]
        print(label, *(pairs if details else [pairs[i] for i in (0, 4, 21, 22)]))
    if details:
        print("DEV ΔQLIKE к DYN842_D, DYN842_J, лучшему из 25, L_J, XP. Верхние границы six по 5,22,44")
        for m, b, h in product(ROUNDS, YEARS, MAIN):
            k = m, b, YEARS[b], h
            r = ledger[k]
            deltas = [r["loss"] - ref[k[1:] + (p,)]["loss"]
                      for p in ("DYN842_D", "DYN842_J", r["best_control"], *BASES)]
            limits = [stress[k + (p,)][f"six_{length}"] for p, length in product(BASES, LENGTHS)]
            print(m, YEARS[b], h, *(f"{v:+.9g}" for v in deltas + limits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="все h и сравнения с прежними контролями")
    args = parser.parse_args()
    rc = receipt()
    ref, per, rivals, names = controls()
    trail, ledger, tasks, diag, stress, decision = tables(rc["outputs"], names)
    coverage(trail, ledger, ref)
    wins = outcomes(ledger, ref, rivals)
    report = verdict(rc, ledger, tasks, diag, stress, decision, per, rivals, names, wins)
    print_results(report, trail, ledger, stress, ref, args.details)
    print(f"PASS DEV 299801→{rc['counter_after']}, 3960/540/1020/60/120/60. "
          f"Пройдено {rc['passed']}/60, все шесть {rc['eligible']}. Итоговый допуск не оценивался.")


if __name__ == "__main__":
    main()
