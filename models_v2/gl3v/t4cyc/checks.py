"""Проверки гейтов G2–G6: таблица листа против отчёта R12 (в), (в2), (в3), (з), против первоисточников и `ABL.md`. Только чтение."""
from __future__ import annotations

import re

from . import abl as ablm
from . import build, facts
from .src import P, T4, Src, fmt, md_rows

OTCHET = P + "OTCHET_R12.md"
LAT = str.maketrans("OCM", "ОСМ")


def _norm(s: str) -> str:
    return s.translate(LAT)


def report_table(src: Src, head: str) -> list:
    return md_rows(src.text(OTCHET), head)


def repro_diffs(src: Src, d: dict | None = None) -> tuple:
    """(строк в (в), список расхождений): строки C1–C10 листа против раздела (в) `OTCHET_R12.md` по (цикл, h, шкала)."""
    d = d or build.gather(src)
    ref = {(r[0], r[1], _norm(r[2])): r for r in report_table(src, "## (в) ")}
    mine = {(r["cycle"], r["h"], r["scale"]): r for r in d["rows"] if r["in_total"] and 1 <= r["n"] <= 10}
    diffs = [f"нет строки в (в): {k}" for k in mine if k not in ref] + [f"нет строки в листе: {k}" for k in ref if k not in mine]
    for k, r in mine.items():
        o = ref.get(k)
        if not o:
            continue
        pairs = [("метрика", _norm(r["metric"]), _norm(o[3])), ("строк R1", str(r["n_r1"]), o[4]), ("что проверялось", r["checked"], o[5]), ("что принято", r["accepted"], o[6]),
                 ("принято ступеней", str(r["n_acc"]), o[7]), ("F dev до", r["f_before"], o[8]), ("F dev после", r["f_after"], o[9])]
        diffs += [f"{k}: {n}: лист {a!r} ≠ (в) {b!r}" for n, a, b in pairs if a != b]
    return len(ref), diffs


def repro(src: Src) -> int:
    n, diffs = repro_diffs(src)
    print(f"(в): строк {n}, расхождений {len(diffs)}")
    for x in diffs:
        print("  ", x)
    return 1 if diffs else 0


def c11c13_diffs(src: Src, d: dict | None = None) -> tuple:
    d = d or build.gather(src)
    d3, d2 = [], []
    ref3 = {(r[0], r[1]): r for r in report_table(src, "## (в3) ")}
    mine3 = {(x["cycle"], x["h"]): x for x in d["r1sum"]}
    for k in set(ref3) | set(mine3):
        o, x = ref3.get(k), mine3.get(k)
        if not o or not x:
            d3.append(f"(в3) {k}: строка есть только в одном месте")
            continue
        st = d["status"][int(k[0][1:])]
        for n, a, b in (("кандидатов", str(x["cand"]), o[2]), ("прошли R1", str(x["passed"]), o[3]), ("лучший", x["best"], o[4]), ("проверка", st, o[5])):
            if a != b:
                d3.append(f"(в3) {k}: {n}: лист {a!r} ≠ (в3) {b!r}")
    ref2 = {(r[0], r[1]): r for r in report_table(src, "## (в2) ")}
    mine2 = {(f"C{n}", h): fmt(v[0]) for (n, h), v in d["full"].items()}
    for k in set(ref2) | set(mine2):
        if k not in ref2 or k not in mine2:
            d2.append(f"(в2) {k}: строка есть только в одном месте")
        elif ref2[k][2] != mine2[k]:
            d2.append(f"(в2) {k}: лист {mine2[k]!r} ≠ (в2) {ref2[k][2]!r}")
    late = [r for r in d["rows"] if r["n"] >= 11]
    probs = []
    if not any(r["n"] == 13 and r["note"].startswith(f"диагностика, ступеней нет, reg {d['reg'][13]['reg']} / res {d['reg'][13]['res']}") for r in late):
        probs.append("C13: нет пометки «диагностика, ступеней нет, reg N / res M»")
    if d["reg"][13]["res"] != 0 or d["reg"][13]["reg"] != 61:
        probs.append(f"C13: в реестре reg {d['reg'][13]['reg']} / res {d['reg'][13]['res']}, ожидалось 61 / 0")
    for n, hs in ((11, {"1", "5", "22"}), (12, {"1", "5", "22"}), (13, {"5, 22"})):
        if {r["h"] for r in late if r["n"] == n} != hs:
            probs.append(f"C{n}: набор h в таблице листа ≠ {sorted(hs)}")
    return d3, d2, probs


def c11c13(src: Src) -> int:
    d3, d2, probs = c11c13_diffs(src)
    bad = d3 + d2 + probs
    print(f"C11–C13: {'ok' if not probs else 'ОТКАЗ'}; (в3) расхождений {len(d3)}; (в2) расхождений {len(d2)}")
    for x in bad:
        print("  ", x)
    return 1 if bad else 0


def _path(source: str) -> str:
    first = source.split("; ")[0]
    m = re.match(r"^(.*):\d+$", first)
    return m.group(1) if m else first


def reasons_diffs(src: Src, d: dict | None = None) -> tuple:
    """(не принятых ступеней, дословных, нарушения): `reason` каждой не принятой ступени — подстрока своего файла-источника;
    слова ворот замены цикла 7 — подстрока `C7_DEV.md`."""
    d = d or build.gather(src)
    total, ok, bad = 0, 0, []
    for s in d["steps"]:
        if s["decision"] == "принята":
            continue
        total += 1
        good = s["reason"] in src.text(_path(s["source"]))
        rf = s["reason_final"]
        if good and rf.startswith("не прошла ворота замены"):
            good = rf[rf.index("(") + 1:-1] in src.text(T4 + f"C{s['cycle'][1:]}/C{s['cycle'][1:]}_DEV.md")
        if good and len(s["gates"]) == 6 and s["reason"] != "прошла":  # буквы ворот в причине = невыполненные ворота а, б, в, г, д, е файла
            good = set(re.findall(r"(?:^|; )([абвгде])(?=[ <>])", s["reason"])) == {"абвгде"[i] for i, c in enumerate(s["gates"]) if c == "0"}
        if good:
            ok += 1
        else:
            bad.append(f"{s['cycle']} h{s['h']} {s['step']}: причины нет дословно в {s['source']}: {s['reason'][:60]!r}")
    for x in d["c14"] + d["c15"]:  # LightGBM: не гибрид, но причина тоже дословна
        if x["decision"] == "принята":
            continue
        total += 1
        if x["reason"] in src.text(_path(x["source"])):
            ok += 1
        else:
            bad.append(f"{x['cycle']} {x['id']}: причины нет дословно в {x['source']}: {x['reason'][:60]!r}")
    return total, ok, bad


def reasons(src: Src) -> int:
    total, ok, bad = reasons_diffs(src)
    print(f"причин: {ok} из {total}, пересказанных вручную: {total - ok}")
    for x in bad:
        print("  ", x)
    return 1 if bad else 0


def abl_diffs(src: Src, d: dict | None = None) -> tuple:
    d = d or build.gather(src)
    raw = src.csv(ablm.ABL_CSV)
    diffs = []
    if len(raw) != len(d["abl"]):
        diffs.append(f"строк в ABL_TABLE.csv {len(raw)} ≠ строк в таблице листа {len(d['abl'])}")
    md = d["abl_md"]
    for r in raw:
        if r["id"] == "BASE":
            continue
        want = r["final"] if r["final"] in ablm.CLASS else None  # md_decisions хранит класс решения под его названием из ABL_TABLE
        if want is None:
            diffs.append(f"h{r['h']} {r['id']}: решение {r['final']!r} не из списка")
        elif md.get((r["h"], r["id"])) != want:
            diffs.append(f"h{r['h']} {r['id']}: ABL_TABLE {r['final']!r} ≠ ABL.md разд. 1 {md.get((r['h'], r['id']))!r}")
        if r["final"] != r["dev_class"]:
            diffs.append(f"h{r['h']} {r['id']}: final {r['final']!r} ≠ dev_class {r['dev_class']!r}")
    keys = {(r["h"], r["id"]) for r in raw}
    diffs += [f"в ABL.md разд. 1 есть {k}, в ABL_TABLE.csv нет" for k in md if k not in keys]
    ref = {(r[0], r[1]): r for r in report_table(src, "## (з) ")}
    for a in d["abl"]:
        o = ref.get((a["h"], a["variant"]))
        if not o:
            diffs.append(f"h{a['h']} {a['variant']}: нет в (з)")
            continue
        for n, x, y in (("М17 dev", f"{a['m17_dev_before']} → {a['m17_dev_after']}", o[5]), ("решение", a["decision"], o[15]), ("проверка", a["verification"], o[16])):
            if x != y:
                diffs.append(f"(з) h{a['h']} {a['variant']}: {n}: лист {x!r} ≠ (з) {y!r}")
    return len(raw), diffs


def abl(src: Src) -> int:
    n, diffs = abl_diffs(src)
    print(f"ABL: строк {n}, расхождений {len(diffs)}; решения {'совпали' if not any('ABL.md' in x for x in diffs) else 'НЕ совпали'} с разд. 1")
    for x in diffs:
        print("  ", x)
    return 1 if diffs else 0


def verify(src: Src) -> int:
    st = {n: facts.verify_last(src, n) for n in range(0, 14)}
    k = sum(1 for v in st.values() if v)
    print(f"статусов: {k}, нет строки: {len(st) - k}; последняя строка по объекту")
    for n, v in st.items():
        print(f"  C{n}: {facts.status_text(v)} (объектов {len(v)})")
    return 0
