"""Р6-K8E, K8-5: решение по h цикла 8 — R1 (а)–(е) по записанным рядам единиц dev и правила карточек (разд. 3). Реестра и диска здесь нет (кроме чтения единицы вызывающим).

`r1_rows(u)` — R1 заново, через `t4c2/rule.py` (`run_calc.r1_row`), по рядам единицы (`u["series"]`): каждая ступень против своей базы и контролей карточки (`run_steps.CTLS`):
  h1: HH против B0 (HH½, HHk, HHp), HH½ против B0 (HHk½, HH½p), HHi против принятого S1; h5: ANC-L, ANC-Ly, P5½ против ANC (плацебо); h22: P22 (M22, P22p), M22 (M22p), HK22 против S1 (HK22p).
`simplify_rows(u)` — путь упрощения (42)/(87) для h5 по цепочке ANC → ANC-L → ANC-Ly → P5½ против ANC до первого непрошедшего (потеря М17 ≤ 0,5 %, верхняя граница 90 % ≤ 1,0 %).
`decide(h, rows, simp, m17)` — чистая функция правил карточек: F, путь («улучшение» / «упрощение» / нет), точная по (92), простая. к2 (19 перестановок) здесь не участвует: печатается рядом, не входит в (а)–(е)."""
from __future__ import annotations

from models_v2.gl3v.t4c8 import run_calc as RC, run_steps as ST

CHAIN5 = RC.SIMPLIFY_H5                                   # ANC-L, ANC-Ly, P5½ (после ANC)
ORDER = {1: ("HH", "HH½"), 5: CHAIN5, 22: ("P22", "M22")}
S2NAME = {1: "HHi", 22: "HK22"}
PARAMS = {"B0": 0, "HH": 18, "HH½": 0, "HHi": 17, "ANC-L": 18, "ANC-Ly": 18, "P5½": 0, "P22": 18, "M22": 0, "HK22": 18}     # `pick` (42): сложность, ladder.n_params


def _ctx(u: dict) -> dict:
    return {"key": u["key"], "h": u["h"]}


def decide(h: int, rows: dict, simp: list, m17: dict) -> dict:
    """rows: имя ступени -> строка R1 (нужен ключ pass); simp: строки (42) в порядке цепочки (name, pass) до первого непрошедшего; m17: имя -> М17 dev (включая B0).
    -> f, s1, s2, path, improved, passers, exact (92), simple. «Улучшение» = R1 против базы; «упрощение» — (42) против ANC (только h5)."""
    ok = lambda n: bool(rows.get(n, {}).get("pass"))  # noqa: E731
    out = dict(f="B0", s1=None, s2=None, path="нет", improved=[], passers=[], exact="B0", simple="B0")
    if h == 5:
        imp = [n for n in CHAIN5 if ok(n)]
        pas = [s["name"] for s in simp if s["pass"]]
        accepted = list(dict.fromkeys(imp + pas))
        f = min(imp, key=lambda n: m17[n]) if imp else (min(pas + ["B0"], key=lambda n: m17[n]) if pas else "B0")
        exact = min(accepted, key=lambda n: m17[n]) if accepted else "B0"
        simple = pas[-1] if pas else ("B0" if not imp else min(imp, key=lambda n: PARAMS[n]))        # простая — последний прошедший (42); (42) не прошёл, улучшение прошло — наименее сложное из принятых
        return out | dict(f=f, s1=f if f != "B0" else None, path="улучшение" if imp else ("упрощение" if pas else "нет"), improved=imp, passers=pas, exact=exact, simple=simple)
    s1 = next((n for n in ORDER[h] if ok(n)), None)
    if s1 is None:
        return out
    f = S2NAME[h] if ok(S2NAME[h]) else s1
    acc = [s1] + ([S2NAME[h]] if f != s1 else [])
    return out | dict(f=f, s1=s1, s2=f if f != s1 else None, path="улучшение", improved=acc, exact=min(acc, key=lambda n: m17[n]), simple=min(acc, key=lambda n: PARAMS[n]))


def r1_rows(u: dict, strict: bool = True) -> dict:
    """R1 по рядам единицы: имя -> строка `run_calc.r1_row`. S2 считается над S1, принятым по пересчитанным строкам."""
    h, ser, c, rows = u["h"], u["series"], _ctx(u), {}
    for nm in ORDER[h]:
        rows[nm] = RC.r1_row(c, ser, nm, "B0", ST.CTLS[h][nm], strict, "S1")
    s1 = None if h == 5 else next((n for n in ORDER[h] if rows[n]["pass"]), None)
    if s1 is not None and h in S2NAME and S2NAME[h] in ser:
        n2 = S2NAME[h]
        rows[n2] = RC.r1_row(c, ser, n2, s1, ST.CTLS[h][n2], strict, "S2")
    for nm, r in rows.items():
        r["role"], r["ctl"] = "step", {k: dict(v) for k, v in r["ctl"].items()}
    return rows


def simplify_rows(u: dict, strict: bool = True) -> list:
    """(42)/(87) для h5 против ANC (B0 единицы) по цепочке до первого непрошедшего; пусто для h1 и h22. Строка: name, loss_pct, upper90_pct, pass."""
    if u["h"] != 5:
        return []
    out = []
    for nm in CHAIN5:
        s = RC.simplify(_ctx(u), u["series"], nm, strict)
        out.append(s)
        if not s["pass"]:
            break
    return out


def accepted_by_rules(u: dict, strict: bool = True) -> dict:
    """Полное решение по единице: строки R1, строки (42), решение `decide` по М17 dev рядов единицы."""
    rows, simp = r1_rows(u, strict), simplify_rows(u, strict)
    m17 = {k: float(v["m17"]) for k, v in u["scores"].items()}
    return dict(rows=rows, simp=simp, dec=decide(u["h"], rows, simp, m17))
