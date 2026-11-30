"""Р7-K10, K10-4: отчёт `C10_DEV.md` (счёт dev цикла 10, шкала О) и таблицы `C10_R1.csv`, `C10_MECH.csv`, `C10_YEARS.csv`, `C10_TICK.csv`, `C10_SNAPS.csv`; full — `repf10.py` (`C10_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c10.rep10 --write [dev|full]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c10.rep10 --check [dev|full]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) пересчитывается заново по рядам единиц (`stat10.r1_row` с контролями карточек `ladder10.CTLS`), решение сверяется с итогом бегуна; sha кода и карточек в шапке —
из ЗАПИСИ расчёта (реестр, строка регистрации), не из живого модуля (№ 230 а). Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок.
N Холма — число пар цикла без B0 и G (22, по строкам `T4C10*` своей регистрации, № 178/215); N программы — по положению последней регистрации цикла."""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import io10 as IO, ladder10 as LD, stat10 as S
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c9 import rep9 as R9

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C10"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
BASE = {1: "HH½ (гибрид h1 цикла 8, ряд единицы `T4C8H1`)", 5: "F5c (принятая точка цикла 9)", 22: "HS22 (⅔ ln M22 + ⅓ ln P5½, как итог цикла 9; ряд единицы `T4C8H22` с PIN)"}
PEEK = "исследовательская, после просмотра dev-диагностики Р7-ARH10 (точка видна до регистрации): первая цифра — потолок"
ROW_COLS = ["h", "slot", "name", "base", "m17_base", "m17_alt", "adv_pct", "years_better", "year_worst_pct", "years_better_active", "tickers_better", "p_dm", "p_old", "p_holm_N", "se_pct", "mde_pct", "a", "b", "c", "d", "e42", "f_ctl",
            "pass", "reason"]
DEVIATIONS = ("↺ отступления от карточек (раскрыты до выводов): (1) включение года — пул ≥ 200 дат (в карточке 252: у h1 в 2017 году 251 дата пула, 2018 год не был бы активен; просмотр ARH10 брал 200); "
              "(2) выбор точки внутри R — правило карточки «≥ 2 из 3 блоков, из допущенных наибольший средний выигрыш, ничья — сильнее сжатие» (`walk10.decide_mean`), а не `proc_r.decide`; "
              "(3) блоки валидации — `t4c7.walk.blocks_of` с эмбарго h (а не mini-R просмотра): числа цикла могут отличаться от просмотра; "
              "(4) столбец xWs признака G11 в full-складе M10 пуст, взят из `C1_m10_tables.r2` (даты ≤ 2021-12-30), далее NaN → 0; (5) F = первая ступень по порядку F1 → HG → INT, прошедшая R1 (а)–(е).")


def load_unit(h: int, out=IO.OUT) -> dict:
    with open(IO.unit_path(h, out), "rb") as f:
        o = pickle.load(f)
    if IO.digest(o["u"]) != o["digest"]:
        raise ValueError(f"h{h}: digest единицы не сходится с содержимым")
    return o["u"]


def n_cycle(path=reestr.REESTR) -> dict:
    """Пары dev `T4C10*` и N программы на момент последней регистрации цикла (по положению строки; хвост реестра не влияет); N Холма — пары без B0 и G."""
    rows = reestr.read(path)
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C10")]
    if not own:
        raise ValueError("цикл 10 не зарегистрирован")
    upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    hyp = [r for r in rows if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C10") and r["id"].split(".")[-1] not in LD.NOT_HYP]
    first = rows[own[0]]
    return {"всего": len(own), "N": len(hyp), "программа": len(upto) + reestr.n_prior(), "code_sha": first["code_sha"][:12], "params_sha": first["params_sha"][:12], "время": first["time"]}


def rows_again(u: dict) -> dict:
    h, ser, out = u["h"], u["series"], {}
    for nm, r0 in u["rows"].items():
        base, ctls = LD.CTLS[h][nm]
        r = S.r1_row({"key": u["key"], "h": h}, ser, nm, base, ctls, True, r0["slot"])
        if r["pass"] != r0["pass"] or abs(r["m17_alt"] - r0["m17_alt"]) > 1e-15:
            raise RuntimeError(f"h{h} {nm}: пересчёт R1 ({r['pass']}) не совпал с бегуном ({r0['pass']})")
        out[nm] = r
    return out


def r1_table(u: dict, rows: dict, n: int) -> pd.DataFrame:
    h, ser = u["h"], u["series"]
    ph = S.holm({nm: r["p_dm"] for nm, r in rows.items()}, n) if rows else {}
    out = []
    for nm, r in rows.items():
        c = S.compare(u["key"], h, ser[r["base"]], ser[nm])
        out.append(dict(h=h, slot=r["slot"], name=nm, base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], years_better=r["years_better"], year_worst_pct=100 * r["year_worst"],
                        years_better_active=r["years_better_active"], tickers_better=r["tickers_better"], p_dm=r["p_dm"], p_old=r["p_old"], p_holm_N=ph[nm], se_pct=c["se_pct"], mde_pct=c["mde_pct"], a=r["a"], b=r["b"], c=r["c"],
                        d=r["d"], e42=r["e42"], f_ctl=r["f_ctl"], **{"pass": r["pass"]}, reason=r["reason"]))
    return pd.DataFrame(out).reindex(columns=ROW_COLS)


def mech_table(u: dict) -> pd.DataFrame:
    h, ser = u["h"], u["series"]
    out = []
    for a, b in LD.MECH[h]:
        c = S.compare(u["key"], h, ser[b], ser[a])
        out.append(dict(h=h, alt=a, base=b, m17_base=c["m17_base"], m17_alt=c["m17_alt"], adv_pct=100 * c["adv"], p_dm=c["p_dm"], se_pct=c["se_pct"], mde_pct=c["mde_pct"], T=c["T"]))
    return pd.DataFrame(out)


def snaps_table(u: dict) -> pd.DataFrame:
    out = []
    for nm, t in u["snaps"].items():
        for _, r in t.iterrows():
            out.append(dict(h=u["h"], run=nm, year=int(r["year"]), active=bool(r["active"]), n_dates=int(r["n_dates"]), n_pairs=int(r["n_pairs"]), point=float(r["point"]), blocks_won=int(r["won"])))
    return pd.DataFrame(out, columns=["h", "run", "year", "active", "n_dates", "n_pairs", "point", "blocks_won"])


def verdict(h: int, u: dict, rows: dict) -> str:
    m = {k: v["m17"] for k, v in u["scores"].items()}
    f = u["f_name"]
    if f == "B0":
        best = max(rows.values(), key=lambda r: r["adv"], default=None)
        why = f" Ближайшая ступень {best['name']}: {100 * best['adv']:+.2f} % к базе, не прошла: {best['reason']}." if best else ""
        txt = f"ступень лестницы не принята: **F ≡ B0** ({BASE[h]}), М17 dev {m['B0']:.4f}; строки лестницы справочные.{why}"
    else:
        txt = f"**принят F = {f}** (R1 (а)–(е) против B0); М17 dev {m[f]:.4f} против B0 {m['B0']:.4f} ({100 * (1 - m[f] / m['B0']):+.2f} %). **Пометка: {PEEK}.**"
    c2 = u["c2"]
    k2 = (f" к2 ({c2['n']} перестановок блоками по 22): p = {c2['p']:.3f}, не хуже F — {c2['n_le']} из {c2['n']}; к2 в (а)–(е) не входит, печатается рядом"
          + ("; **p к2 ≥ 0,10: при строгом чтении «p < 0,10» контроль к2 не пройден**." if c2["p"] >= 0.10 - 1e-12 else ".") if c2 else " к2 не считался (F ≡ B0).")
    return f"**Итог.** {txt}{k2} к1 (`C1k`) М17 dev {m['C1k']:.4f}. Ориентир цели {GOAL[h]:.3f} — решение только по full."


def md_h(h: int, u: dict, rows: dict, n: dict) -> list:
    sers = ["B0", "F", *u["rows"]]
    mech = mech_table(u)
    out = [f"## h = {h}", "", verdict(h, u, rows), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31, вход другого горизонта у {u['n_in']} строк. Пар dev в реестре: {len(LD.registered(h))}.", "",
           f"### {h}.1 База B0 = {BASE[h]}; М17 dev рядов цикла", R9.md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), "",
           f"### {h}.2 R1 (а)–(е), p = 0,10 (DM по STAT_CARD): adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) М17 ≤ базы, (е) по точке лучше контролей; "
           f"p_holm_N — Холм m = {n['N']} (справочно); se_pct, mde_pct — SE разности и MDE = 2,123·SE в % от М17 базы (мощность)", R9.md(r1_table(u, rows, n["N"]), 4), "", R9.ctl_lines(rows), "",
           f"### {h}.3 Механизм (печатается всегда, в решение не входит): alt против base, p DM, SE и MDE", R9.md(mech, 4), "",
           f"### {h}.4 По годам (М17 года, dev)", R9.md(R9.years_table(u, sers), 4), "", f"### {h}.5 По бумагам (QLIKE dev): B0, F, разность %", R9.md(R9.tick_table(u), 4), ""]
    sn = snaps_table(u)
    if len(sn):
        out += [f"### {h}.6 Процедура R по годам (пул ≥ 200 дат; точка — λ или число деревьев, 0 — g ≡ 0; blocks_won — выигранных блоков из 3)", R9.md(sn, 3), ""]
    return out


def h5_section(n: dict) -> list:
    return ["## h = 5", "", "**Итог.** отказ с доводом (карточка `C10_CARD_h5.md`): кандидатов на ступень нет, **F ≡ F5c цикла 9**; счёта цикла 10 по h5 нет, регистрация — только Г-пара `T4C10H5.G` (диагностика Р7-ARH10, до регистрации). "
            "Довод (dev, потолок): " + LD.G_DESC[5] + f". Ориентир цели {GOAL[5]:.3f} — решение только по full цикла 9.", ""]


def outputs(out_dir=IO.OUT) -> dict:
    us = {h: load_unit(h, out_dir) for h in LD.CALC_HS}
    res = {h: rows_again(us[h]) for h in LD.CALC_HS}
    for h in LD.CALC_HS:
        want = next((s for s in LD.ORDER[h] if res[h][s]["pass"]), "B0")
        if want != us[h]["f_name"]:
            raise RuntimeError(f"h{h}: решение по R1 ({want}) ≠ итог бегуна ({us[h]['f_name']})")
    n = n_cycle()
    allp = S.holm({f"{h}.{nm}": r["p_dm"] for h in LD.CALC_HS for nm, r in res[h].items()}, n["N"])
    pmin = min(allp.values())
    acc = {h: us[h]["f_name"] for h in LD.CALC_HS}
    body = ["# Гибрид (команда 4), цикл 10, h = 1, 5, 22: внутренняя архитектура (ядро HAR-J + обучаемая поправка), счёт dev на шкале О", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)), DM — одна методика STAT_CARD; карточки `C10_CARD_h{{1,5,22}}.md`; пары зарегистрированы до счёта "
            f"({n['время']}): {n['всего']}, N Холма = {n['N']} (без B0 и G), N программы на момент регистрации = {n['программа']} (по положению в реестре); code_sha {n['code_sha']}, params_sha {n['params_sha']} (из записи регистрации). "
            f"Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено); все числа SBER — потолок. Принято на dev: " + (", ".join(f"h{h}: {f}" for h, f in acc.items() if f != "B0") or "ничего")
            + f". Точки — {PEEK}. По Холму m = {n['N']} наименьший p_holm_N среди ступеней цикла — {pmin:.3f}" + (" (ни одна ступень не значима по Холму)" if pmin >= 0.05 else "")
            + ". FIX не выпускается: выпуск — интегратор после независимой проверки.", "", DEVIATIONS, ""]
    body += md_h(1, us[1], res[1], n) + h5_section(n) + md_h(22, us[22], res[22], n)
    cat = lambda f: pd.concat([f(h) for h in LD.CALC_HS])  # noqa: E731
    return {"C10_DEV.md": "\n".join(body) + "\n", "C10_R1.csv": cat(lambda h: r1_table(us[h], res[h], n["N"])).to_csv(index=False), "C10_MECH.csv": cat(lambda h: mech_table(us[h])).to_csv(index=False),
            "C10_YEARS.csv": cat(lambda h: R9.years_table(us[h], ["B0", "F"])).to_csv(index=False), "C10_TICK.csv": cat(lambda h: R9.tick_table(us[h])).to_csv(index=False),
            "C10_SNAPS.csv": cat(lambda h: snaps_table(us[h])).to_csv(index=False)}


def main(argv: list) -> None:
    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in ("dev", "full")):
        raise SystemExit(__doc__)
    part, chk = (rest[0] if rest else None), flags[0] == "--check"
    out = {}
    if part in (None, "dev"):
        out.update(outputs())
    if part in (None, "full"):
        from models_v2.gl3v.t4c10 import repf10
        out.update(repf10.outputs(chk))
    bad = R9.sync(out, chk, DOC)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
