"""Пункт 6: счётчик попыток. POPYTKI.csv: число строк, дубли (ступень, форма), покрытие svodka/VSE_PARY.csv, csv с числами full/2019 для пар вне POPYTKI.
Запуск: python3 p6_schetchik.py"""
import csv, re
from collections import Counter
from pathlib import Path
from v13_lib import DOC


def rd(p):
    t = Path(p).read_text(encoding="utf-8")
    delim = ";" if t.splitlines()[0].count(";") > t.splitlines()[0].count(",") else ","
    return list(csv.DictReader(t.splitlines(), delimiter=delim))


pop = rd(DOC / "POPYTKI.csv")
pairs = [(r["stupen"], r["forma"]) for r in pop]
cnt = Counter(pairs)
print("строк в POPYTKI.csv:", len(pop), "; уникальных пар:", len(cnt), "; дублей пар:", sum(v - 1 for v in cnt.values()), [k for k, v in cnt.items() if v > 1])
nums = [int(r["popytka"]) for r in pop]
print("номера попыток: от", min(nums), "до", max(nums), "; подряд без пропусков и повторов:", nums == list(range(1, len(nums) + 1)))
print("по кругам:", dict(Counter(r["krug"] for r in pop)))
pset = set(pairs)
vp = rd(DOC / "svodka/VSE_PARY.csv")
vpairs = [(r["stupen"], r["forma"]) for r in vp]
print("VSE_PARY: строк", len(vp), "; уникальных пар", len(set(vpairs)), "; дублей", len(vpairs) - len(set(vpairs)),
      "; нет в POPYTKI:", sorted(set(vpairs) - pset)[:10], "; в POPYTKI, но нет в VSE_PARY:", len(pset - set(vpairs)), sorted(pset - set(vpairs))[:10])
# все csv с числами full/2019 (по заголовку), ключи (ступень, форма)
bad = {}
scanned = []
for p in sorted(DOC.rglob("*.csv")):
    if p.name == "POPYTKI.csv":
        continue
    try:
        rows = rd(p)
    except Exception as e:
        print("не прочитан", p, e)
        continue
    if not rows:
        continue
    cols = list(rows[0])
    sc = next((c for c in cols if c in ("stupen", "ступень")), None)
    fc = next((c for c in cols if c in ("forma", "форма")), None)
    has_num = any(re.search(r"full|2019", c) for c in cols) or (("metrika" in cols) and any("full" in (r.get("metrika") or "") or "2019" in (r.get("metrika") or "") for r in rows))
    # строки OCENKA_dev: только dev, но проверяем, не просочилось ли M17_2019/full в metrika
    if sc and fc and has_num:
        scanned.append(p.relative_to(DOC).as_posix())
        for r in rows:
            k = (r[sc], r[fc])
            if k not in pset and r.get("kartina") not in ("obshchaya_osn",) and not r[sc].startswith(("UPR", "LAD")):
                bad.setdefault(p.relative_to(DOC).as_posix(), set()).add(k)
print("csv с full/2019 и ключами (ступень, форма):", scanned)
print("пары вне POPYTKI в этих csv:", {k: sorted(v)[:8] for k, v in bad.items()} or "нет")
# dev-файлы: нет ли в них столбцов/метрик full и 2019
for p in sorted(DOC.glob("OCENKA_dev*.csv")):
    rows = rd(p)
    ms = Counter(r.get("metrika", "") for r in rows)
    hit = {m for m in ms if "full" in m or "2019" in m}
    print(p.name, "строк", len(rows), "метрики full/2019 внутри:", sorted(hit) or "нет")
