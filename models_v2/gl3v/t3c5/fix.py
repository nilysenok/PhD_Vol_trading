"""Р3-LGB5 / Р3-H-T3: версии LightGBM для заморозки (`T3/FIX/FIX_READY.md`; генератор --write/--check).

h5: точная `T3-FULL` + КЛ4 (выбор KAL), простая `T3c5.U5` + КЛ1 (выбор по правилу (24) на самом ряде, `KAL3_OSN.csv`, толкование (37));
правило (10) — КЛ1 у обеих сторон, КЛ4 (перенесённая) — справочно. h1: F2f / F1, h22: F3; простой версии нет (толкование (36)).
Множитель КЛ — `kal.pit.factor` (импорт), каждое зерно своими закрытыми парами; dev — t⁺ ≤ 31.12.2021. Числа — только из рядов; файлы рядов только читаются.
"""
from __future__ import annotations

import hashlib
import sys

import pandas as pd

from models_v2.gl3v.common import data, evalq, m17, m17_table
from models_v2.gl3v.kal import pit
from models_v2.gl3v.t3c3.report import _f, _t
from models_v2.gl3v.t3c5 import fit
from models_v2.gl3v.upr import nums, spec as S

H, GOALS = 5, m17_table.TARGET["LGB"]
GOAL = GOALS[1]
SERIES = {"dev": ("T3.F", "T3c5.U5"), "full": ("T3-FULL", "T3c5.U5.full")}
PATH = fit.core.ROOT / "docs/otchety/gl3v/T3/FIX/FIX_READY.md"
KAL3 = fit.core.ROOT / "docs/otchety/gl3v/KAL/KAL3_OSN.csv"
_TP: dict = {}
_C: dict = {}


def frames(id_: str, h: int = H, seeds=None) -> list:
    out = []
    for s in fit.SEEDS if seeds is None else seeds:
        d = pd.read_parquet(fit.OUT / f"{id_}.h{h}.s{s}.parquet")[["date", "ticker", "rv", "f"]]
        out.append(d.assign(date=pd.to_datetime(d["date"])))
    return out


def calibrated(fr: list, var: str | None, h: int = H) -> list:
    if var is None:
        return fr
    if h not in _TP:
        _TP[h] = data.load("full")[["date", "ticker", f"tp{h}"]].rename(columns={f"tp{h}": "tp"})
    out = []
    for d in fr:
        m = d.merge(_TP[h], on=["date", "ticker"], how="left", validate="one_to_one")
        assert not m["tp"].isna().any(), "нет t⁺ у строки ряда"
        out.append(m.assign(f=m["f"].to_numpy(float) * pit.factor(m, var))[["date", "ticker", "rv", "f"]])
    return out


def pair(scope: str, a: list, b: list, h: int = H) -> dict:
    yrs = S.DEV_YEARS if scope == "dev" else S.FULL_YEARS
    L = nums.pair_L(a, b)
    L = L[L["year"].isin(yrs)]
    R = m17.robust(L, ["a", "b"], yrs, base="a", tol=nums.TOL_EQ)
    return {"R": R, "d1": evalq.d1(L, ["a", "b"], yrs), "p1": nums.dm_precise_better(L, h)["p1"], "n": len(L), "L": L}


def cell(scope: str, cal: bool, va: str | None = None, vb: str | None = None) -> dict:
    """Ячейка h5: cal=False — без калибровки; cal=True без va — КЛ4 у обеих (как в C5_DEV); иначе КЛ va у точной, vb у простой."""
    if cal and va is None:
        va = vb = "KL4"
    k = (scope, va if cal else None, vb if cal else None)
    if k not in _C:
        a, b = (frames(i) for i in SERIES[scope])
        _C[k] = pair(scope, calibrated(a, k[1]), calibrated(b, k[2]))
    return _C[k]


def kal3(series: str, h: int, mode: str, col: str) -> float:
    d = pd.read_csv(KAL3)
    return float(d[(d["series"] == series) & (d["h"] == h) & (d["mode"] == mode)][col].iloc[0])


def sha_rows(id_: str, h: int = H) -> str:
    return hashlib.sha256(b"".join((fit.OUT / f"{id_}.h{h}.s{s}.parquet").read_bytes() for s in fit.SEEDS)).hexdigest()[:16]


def ok(x) -> str:
    return "да" if x else "нет"


HEAD = ["версия", "ряд", "входов", "М17 без калибровки", "цель", "достигнута", "вариант КЛ (выбор на dev)", "М17 с калибровкой", "достигнута", "М17 dev с КЛ", "D1 dev с КЛ", "D1 full с КЛ", "проверка (без / с калибровкой)"]


def _row(ver, ser, goal, raw, kl, cal, dev, d1, chk, d1d=None) -> list:
    return [ver, f"`{ser}`", 234 if ser != "T3c5.U5" else 23, _f(raw), goal, ok(raw <= goal), kl, _f(cal), ok(cal <= goal), _f(dev), _f(d1d), _f(d1), chk]


def section_h5() -> list:  # xtask: длинная — линейная сборка таблиц h = 5, каждая строка — одна таблица
    full, dev, mix, mixd = cell("full", False), cell("dev", False), cell("full", True, "KL4", "KL1"), cell("dev", True, "KL4", "KL1")
    one, oned, four, fourd = cell("full", True, "KL1", "KL1"), cell("dev", True, "KL1", "KL1"), cell("full", True), cell("dev", True)
    chk = abs(mix["R"]["b"]["m17"] - kal3("T3c5.U5", 5, "выбор по правилу (24)", "M17_full")) < 1e-9
    assert chk, "М17 full простой + КЛ1 не совпал с KAL3_OSN"
    ra, rb, ma, mb = full["R"]["a"], full["R"]["b"], mix["R"]["a"], mix["R"]["b"]
    d = nums.decide(one["R"]["a"]["m17"], one["R"]["b"]["m17"], oned["p1"], GOAL)
    d4 = nums.decide(four["R"]["a"]["m17"], four["R"]["b"]["m17"], fourd["p1"], GOAL)
    raw = nums.decide(ra["m17"], rb["m17"], dev["p1"], GOAL)
    rows = [_row("точная", "T3-FULL", GOAL, ra["m17"], "KL4", ma["m17"], mixd["R"]["a"]["m17"], mix["d1"]["a"], "воспроизведено (VERIFY_FULL) / воспроизведено (VERIFY_KAL: LightGBM h5 КЛ4)", mixd["d1"]["a"]),
            _row("простая", "T3c5.U5", GOAL, rb["m17"], "KL1", mb["m17"], mixd["R"]["b"]["m17"], mix["d1"]["b"], "с замечаниями (VERIFY_R3_H1) / воспроизведено (VERIFY_KAL3: КЛ1)", mixd["d1"]["b"]),
            _row("справочно (КЛ перенесена)", "T3c5.U5", GOAL, rb["m17"], "KL4", four["R"]["b"]["m17"], fourd["R"]["b"]["m17"], four["d1"]["b"], "с замечаниями (VERIFY_R3_H1) / воспроизведено (VERIFY_KAL3: КЛ4, справочно)", fourd["d1"]["b"])]
    rec = "простая" if d["recommended"] == "простая" else "точная"
    r10 = [["КЛ1 у обеих сторон (основная, (37))", _f(d["ratio"], 4), ok(d["ok_goal"]), f"{oned['p1']:.4f}", ok(d["ok_dev"]), ok(d["simple"]), d["recommended"]],
           ["КЛ4 у обеих сторон (КЛ перенесена, справочно)", _f(d4["ratio"], 4), ok(d4["ok_goal"]), f"{fourd['p1']:.4f}", ok(d4["ok_dev"]), ok(d4["simple"]), d4["recommended"]],
           ["без калибровки (справочно)", _f(raw["ratio"], 4), ok(raw["ok_goal"]), f"{dev['p1']:.4f}", ok(raw["ok_dev"]), ok(raw["simple"]), raw["recommended"]]]
    yrs = [[n] + [f"{mix['R'][k]['by_year'][y]:.3f}" for y in S.FULL_YEARS] for n, k in (("точная + КЛ4", "a"), ("простая + КЛ1", "b"))]
    rob = [[n, _f(r["m17"]), _f(r["median"]), f"{r['max']:.4f} ({r['max_ticker']})", _f(r["loto"]["range"]), _f(r["crisis"]["без 2020"]), _f(r["crisis"]["без 2022"]),
            "—" if r["n_impr"] is None else f"{r['n_impr']} / {r['n_worse']} / {r['n_eq']}"] for n, r in (("точная + КЛ4", ma), ("простая + КЛ1", mb))]
    eq = {k: nums.dev_equal(frames(SERIES["full"][i]), frames(SERIES["dev"][i])) for i, k in enumerate(("точная", "простая"))}
    meta = fit.json.loads((fit.OUT / "T3c5.U5.full.h5.s42.json").read_text())
    sh = [["5", "точная", "`T3-FULL`", "см. `T3-FULL.h5.s42.json`", sha_rows("T3-FULL")], ["5", "простая", "`T3c5.U5.full`", meta["code_sha"][:12], sha_rows("T3c5.U5.full")]]
    simp = mixd["R"]["b"]["m17"] < mixd["R"]["a"]["m17"]
    out = ["## h = 5", ""] + _t(HEAD, rows) + ["", f"**Рекомендованная:** {rec} `T3c5.U5` + КЛ1 — по (10) с КЛ1 у обеих сторон: отношение простой к точной {d['ratio']:.4f} ≤ 1,02, цель достигнута, "
           "на dev простая не хуже. Прежняя КЛ4 для простой — строка «справочно (КЛ перенесена)».", "", "### Правило (10)", ""]
    out += _t(["вариант", "простая / точная (М17 full)", "цель достигнута простой", "p1 dev (точная лучше)", "dev: не хуже (p1 ≥ 0,05)", "простая по (10)", "рекомендованная"], r10)
    out += ["", "### Устойчивость (М17 full: точная + КЛ4, простая + КЛ1)", ""] + _t(["ряд", "М17", "медиана бумаг", "худшая бумага", "LOTO размах", "без 2020", "без 2022", "бумаг лучше / хуже / равно точной"], rob)
    out += ["", "М17 по годам:", ""] + _t(["ряд"] + [str(y) for y in S.FULL_YEARS], yrs)
    out += ["", "### Честная половина и оговорки (h = 5)", "",
            f"- Dev: М17 точная {_f(mixd['R']['a']['m17'])}, простая {_f(mixd['R']['b']['m17'])}; full: {_f(ma['m17'])} и {_f(mb['m17'])}. Знак разности "
            + ("одинаков на dev и full." if simp == (mb["m17"] < ma["m17"]) else "меняется между dev и full: преимущество одной стороны на full — просмотр full, не подтверждение."),
            "- КЛ1 простой выбрана по правилу (24) на её собственном ряде (`KAL3_OSN.csv`, толкование (37)); М17 full простой + КЛ1 сверен с `KAL3_OSN.csv` до 1e-9. У точной КЛ4 — выбор `KAL_OSN.csv`.",
            "- Одна пара «точная — простая» на ячейку — не статистика; p1 ≥ 0,05 означает «не обнаружено, что точная лучше», а не равенство.",
            "- Простая = подвыборка признаков при тех же HP, подобранных на 234 признаках (S4b); число оцениваемых параметров — число входов (толкование (15)). Среди 23 есть `rv_d`, `rv_w`, `rv_m` и лаги скачков — как и у точной.",
            "- Dev-часть ряда full против записанного dev-ряда: " + "; ".join(f"{k} — строк {v['n_dev']}, пропусков {v['n_missing']}, max |Δf/f| = {v['max_rel']:.1e}" for k, v in eq.items()) + ".", ""]
    return out + _t(["h", "версия", "ряд", "sha кода (12)", "sha рядов (16)"], sh) + [""]


def section_h1_h22() -> list:
    ids = {"F1": ("T3-FULL", "T3.F", (42, 43, 44)), "F2f": ("T3c5.F2f.full", "T3c2.F2", (0,)), "F3": ("T3c3.F3.full", "T3c3.F3", (0,))}
    fr = lambda k, sc, h: frames(ids[k][0 if sc == "full" else 1], h, ids[k][2])  # noqa: E731
    p1 = {sc: pair(sc, fr("F1", sc, 1), fr("F2f", sc, 1), 1) for sc in ("full", "dev")}
    p22 = {sc: pair(sc, fr("F3", sc, 22), fr("F3", sc, 22), 22) for sc in ("full", "dev")}
    f1k, f3k = kal3_or_osn("t3", 1), kal3_or_osn("T3c3.F3", 22)
    assert abs(p1["full"]["R"]["a"]["m17"] - f1k) < 1e-9 and abs(p22["full"]["R"]["a"]["m17"] - f3k) < 1e-9, "М17 full F1 / F3 не совпал с KAL_OSN"
    g = lambda p, k, sc: p[sc]["R"][k]["m17"]  # noqa: E731
    r1 = [_row("точная (итог цикла 2, принят на dev)", "T3c5.F2f", GOALS[0], g(p1, "b", "full"), "KL0", g(p1, "b", "full"), g(p1, "b", "dev"), p1["full"]["d1"]["b"], "воспроизведено: М17 dev и full (VERIFY_T3H), D1 не проверен / —", p1["dev"]["d1"]["b"]),
          _row("справочно: F1 (прежняя точная)", "T3-FULL", GOALS[0], g(p1, "a", "full"), "KL0", g(p1, "a", "full"), g(p1, "a", "dev"), p1["full"]["d1"]["a"], "М17 full воспроизведён (VERIFY_T3H), D1 не проверен / —", p1["dev"]["d1"]["a"])]
    r22 = [_row("точная", "T3c3.F3", GOALS[2], g(p22, "a", "full"), "KL0", g(p22, "a", "full"), g(p22, "a", "dev"), p22["full"]["d1"]["a"], "воспроизведено (VERIFY_T3H), с замечаниями (VERIFY_C3) / —", p22["dev"]["d1"]["a"])]
    d = 100 * (1 - g(p1, "b", "full") / g(p1, "a", "full"))
    return (["## h = 1", ""] + _t(HEAD, r1) + ["", "**Рекомендованная:** точная `T3c5.F2f` (простой версии нет — причина ниже).", "",
            f"Цель h1 М17 ≤ {GOALS[0]:.3f} не достигнута ни F2f ({g(p1, 'b', 'full'):.4f}), ни F1 ({g(p1, 'a', 'full'):.4f}). F2f против F1: {d:+.2f} % на full (dev цикла 2: +1,6 %); "
            "замена F1 принята по dev, не по full. Независимая проверка F2f — `VERIFY_T3H.md` (воспроизведено, КЛ0, принятие на dev). "
            "Расхождение F1 full: здесь и у проверяющего 0,3843 (0,38426) — среднее потерь трёх зёрен 42–44. `C5_FULL.md` (0,3838) берёт один ряд `T3-FULL.h1.s42` (`report.build_full`: `_rd(\"T3-FULL.h1.s42\")`); пересчёт зерна 42 даёт 0,38382. "
            "Это ошибка отчёта цикла 5: F1 по одному зерну против F2f по трём. Предложение: читать зёрна 42–44 — тогда F2f против F1 +2,76 %, а не +2,65 %; отчёт не правлен.", "",
            "**Простой версии нет:** цели h1 не достигнуты, разрешённые циклы LightGBM израсходованы — 2 из 2 (толкование (36)); упрощение до 23 признаков на h1 записано гипотезой в `C5_DEV.md` и не считалось.", "",
            "## h = 22", ""] + _t(HEAD, r22) + ["", "**Рекомендованная:** точная `T3c3.F3` (простой версии нет — причина ниже).", "",
            f"Цель h22 М17 ≤ {GOALS[2]:.3f} не достигнута: F3 {g(p22, 'a', 'full'):.4f}. **Простой версии нет:** цель не достигнута, циклы израсходованы (толкование (36)); "
            "ступень LT22 не принята на dev (`C5_DEV.md`), упрощение до 23 признаков на h22 не считалось. Исследовательский результат (потолок): full просмотрен.", ""])


def kal3_or_osn(series: str, h: int) -> float:
    d = pd.read_csv(KAL3.with_name("KAL_OSN.csv"))
    return float(d[(d["series"] == series) & (d["h"] == h)]["M17_full"].iloc[0])


def build() -> str:
    head = ["# FIX_READY — LightGBM: версии для заморозки (листы Р3-LGB5, Р3-H-T3)", "",
            "Статус: сводка, не манифест. **Исследовательский результат (потолок)**: М17 full 2017–2025 (основная агрегация, Д7) просмотрен; простой кандидат h5 (23 собственных признака) объявлен до счёта "
            "(`T3/C5/C5_CARD.md` §2), один, без подбора. КЛ простой h5 — КЛ1 по правилу (24) на её ряде (толкование (37)); цели — Ж-312.", ""]
    tail = ["", "## Что нужно для заморозки (манифест пишет дирижёр после коммита)", "",
            "1. **Коммит** рабочего дерева: `models_v2/gl3v/t3c5/*`, `docs/otchety/gl3v/T3/*`, `data/regen/gl3v/T3/T3c5.*`; sha коммита — в манифест. Коммит делает дирижёр.",
            "2. **sha кода и рядов** — таблица h = 5 выше; для калиброванных рядов — код `kal` (sha в `KAL3.md`); пересчитать при заморозке.",
            "3. **Независимая проверка (29):** h5 — точная + КЛ4 воспроизведена; простая + КЛ1: `VERIFY_KAL3.md` воспроизвёл выбор КЛ и числа, но `fix_h --plan 5` не сопоставил строку с версией (проверки правила (10) с КЛ1 нет — `VERIFY_R3_H1.md` считал с КЛ4). "
            "h1 и h22: `VERIFY_T3H.md` — `T3c5.F2f` и `T3c3.F3` воспроизведены, КЛ0, PIT да; D1 проверяющий не пересчитывал."]
    return "\n".join(head + section_h5() + section_h1_h22() + tail + [""])


def main(a: list) -> int:
    if len(a) == 1 and a[0] in ("--write", "--check"):
        text = build()
        if a[0] == "--write":
            PATH.parent.mkdir(parents=True, exist_ok=True)
            PATH.write_text(text)
            print("записан FIX_READY.md")
            return 0
        same = PATH.exists() and PATH.read_text() == text
        print("FIX_READY.md: " + ("совпадает с пересборкой" if same else "РАСХОДИТСЯ с пересборкой"))
        return 0 if same else 1
    print("python3 -m models_v2.gl3v.t3c5.fix --write|--check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
