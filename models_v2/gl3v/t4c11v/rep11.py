"""Р7-K11V, K11V1-5: отчёт `C11V1_DEV.md` (счёт dev угла В1 h22 цикла C11, шкала О) и таблицы `C11V1_R1.csv`, `C11V1_MECH.csv`, `C11V1_YEARS.csv`, `C11V1_TICK.csv`, `C11V1_SNAPS.csv`; full — `repf11.py` (`C11V1_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c11v.rep11 --write [dev|full]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c11v.rep11 --check [dev|full]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) пересчитывается заново по рядам единицы (`stat10.r1_row` с контролями карточки `ladder11.CTLS`), решение сверяется с итогом бегуна; sha кода и карточек в шапке — из ЗАПИСИ расчёта
(реестр, строка регистрации), не из живого модуля (№ 230 а). Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок.
N Холма В1 — число пар dev цикла В1 без B0 и G (10, по строкам `T4C11V1H22.*` своей регистрации, № 178/215); Холм В1 и В2 раздельно ((125)); N программы — по положению последней регистрации цикла."""
from __future__ import annotations

import pickle
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import stat10 as S
from models_v2.gl3v.t4c11v import calc11 as CA, io11 as IO, ladder11 as LD, reg11 as RG
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c9 import rep9 as R9

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C11/V1"
GOAL = 0.700
BASE = "HS22 (⅔ ln M22 + ⅓ ln P5½, итог цикла 9; ряд единицы C8 `T4C8H22` и `T4C8H5` с PIN, равен ряду HS22 единицы C9)"
PEEK = "исследовательская, после просмотра dev-диагностики Р7-ARH-V1 (точки ASY½ и DN видны до регистрации (114)): первая цифра — потолок"
ROW_COLS = ["h", "slot", "name", "base", "m17_base", "m17_alt", "adv_pct", "years_better", "year_worst_pct", "years_better_active", "tickers_better", "p_dm", "p_old", "p_holm_N", "se_pct", "mde_pct", "a", "b", "c", "d", "e42", "f_ctl",
            "pass", "reason"]
DEVIATIONS = ("↺ отступления от карточки (раскрыты до выводов): (1) к2 — перестановка ℓ5 блоками по 22 внутри бумаги генератором `perm9.perm_block` (seed бумаги = [seed, номер бумаги]), а просмотр `V1/diag/v4_ctl.py` брал один поток на все бумаги: "
              "p к2 может отличаться от просмотра (0,05); «к2 при F ≡ B0» посчитан для ASY справочно (карточка требует к2 принятой цепочки; принятой нет); "
              "(2) автор кода — одновременно автор тестов (задание листа); независимая проверка — лист V11V1; "
              "(3) ASYs: при пуле года Y без строк (2017) ряд ≡ HS22; пул — `any()` по строкам t⁺ < 1.1.Y (в просмотре тот же); "
              "(4) старт L-BFGS-B κ = 0 и границы [0, 1] — по карточке; решение не зависит от старта (цель выпукла по κ, эквивалентный мутант, ❓).")


def load_unit(out=IO.OUT) -> dict:
    with open(IO.unit_path(out), "rb") as f:
        o = pickle.load(f)
    if IO.digest(o["u"]) != o["digest"]:
        raise ValueError("digest единицы не сходится с содержимым")
    return o["u"]


def n_program(path=reestr.REESTR) -> int:
    """N программы на момент регистрации цикла C11 (В1, Б, В2): пары (id, h) реестра до последней строки регистрации ОБЪЯВЛЕННЫХ пар цикла (`ladder11.all_pairs`, 14) плюс прежние.
    Граница — по объявленным парам, не по префиксу: строки с префиксом Б/В2, записанные позже и не из объявленных пар, её не сдвигают (№ 178/215)."""
    rows = reestr.read(path)
    declared = {(a, str(b)) for a, b in LD.all_pairs()}
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and (r["id"], str(r.get("h"))) in declared]
    if not own:
        raise ValueError("цикл 11 не зарегистрирован")
    upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return len(upto) + reestr.n_prior()


def n_cycle(path=reestr.REESTR) -> dict:
    """Пары dev `T4C11V1H22.*`, N Холма (без B0 и G) и N программы на момент регистрации цикла (по положению объявленных пар; хвост реестра не влияет, в том числе строки Б и В2)."""
    rows = reestr.read(path)
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith(RG.PREFIXES[0])]
    if not own:
        raise ValueError("цикл 11 В1 не зарегистрирован")
    first = rows[own[0]]
    return {"всего": len(own), "N": RG.n_holm(path), "программа": n_program(path), "code_sha": first["code_sha"][:12], "params_sha": first["params_sha"][:12], "время": first["time"]}


def rows_again(u: dict) -> dict:
    ser, out = u["series"], {}
    for nm, r0 in u["rows"].items():
        base, ctls = LD.CTLS[nm]
        r = S.r1_row({"key": u["key"], "h": 22}, ser, nm, base, ctls, True, r0["slot"])
        if r["pass"] != r0["pass"] or abs(r["m17_alt"] - r0["m17_alt"]) > 1e-15:
            raise RuntimeError(f"{nm}: пересчёт R1 ({r['pass']}) не совпал с бегуном ({r0['pass']})")
        out[nm] = r
    return out


def r1_table(u: dict, rows: dict, n: int) -> pd.DataFrame:
    ser = u["series"]
    ph = S.holm({nm: r["p_dm"] for nm, r in rows.items()}, n) if rows else {}
    out = []
    for nm, r in rows.items():
        c = S.compare(u["key"], 22, ser[r["base"]], ser[nm])
        out.append(dict(h=22, slot=r["slot"], name=nm, base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], years_better=r["years_better"], year_worst_pct=100 * r["year_worst"],
                        years_better_active=r["years_better_active"], tickers_better=r["tickers_better"], p_dm=r["p_dm"], p_old=r["p_old"], p_holm_N=ph[nm], se_pct=c["se_pct"], mde_pct=c["mde_pct"], a=r["a"], b=r["b"], c=r["c"],
                        d=r["d"], e42=r["e42"], f_ctl=r["f_ctl"], **{"pass": r["pass"]}, reason=r["reason"]))
    return pd.DataFrame(out).reindex(columns=ROW_COLS)


def mech_table(u: dict) -> pd.DataFrame:
    ser, out = u["series"], []
    for a, b in LD.MECH:
        c = S.compare(u["key"], 22, ser[b], ser[a])
        out.append(dict(h=22, alt=a, base=b, m17_base=c["m17_base"], m17_alt=c["m17_alt"], adv_pct=100 * c["adv"], p_dm=c["p_dm"], se_pct=c["se_pct"], mde_pct=c["mde_pct"], T=c["T"]))
    return pd.DataFrame(out)


def snaps_table(u: dict) -> pd.DataFrame:
    out = []
    for nm, t in u["snaps"].items():
        for _, r in t.iterrows():
            out.append(dict(h=22, run=nm, year=int(r["year"]), n_pool=int(r["n_pool"]), n_dates=int(r["n_dates"]), kappa=float(r["kappa"])))
    return pd.DataFrame(out, columns=["h", "run", "year", "n_pool", "n_dates", "kappa"])


def marks_lines(u: dict) -> str:
    k = u["marks"]
    a, d = k["asy_vs_asys"], k["dn_vs_dn0"]
    la = "асимметрия доказана" if a["proven"] else "асимметрия и вес раздельно не доказаны"
    ld = "очистка цели доказана" if d["proven"] else "очистка цели не доказана"
    return (f"- ASY против симметричного ASYs: {100 * a['adv']:+.2f} %, p DM {a['p']:.3f} — **{la}** (правило p < 0,10); ASY против ASYL («тот же уровень»): {100 * k['asy_vs_asyl']['adv']:+.3f} %, p DM {k['asy_vs_asyl']['p']:.3f}.\n"
            f"- DN против DN0 (та же процедура без очистки цели): {100 * d['adv']:+.2f} %, p DM {d['p']:.3f} — **{ld}**.")


def verdict(u: dict, rows: dict) -> str:
    m = {k: v["m17"] for k, v in u["scores"].items()}
    f = u["f_name"]
    if f == "B0":
        best = max(rows.values(), key=lambda r: r["adv"], default=None)
        why = f" Ближайшая ступень {best['name']}: {100 * best['adv']:+.2f} % к базе, не прошла: {best['reason']}." if best else ""
        txt = f"ступень лестницы не принята: **F ≡ B0** ({BASE}), М17 dev {m['B0']:.4f}; строки лестницы справочные.{why}"
    else:
        txt = f"**принят F = {f}** (R1 (а)–(е) против B0); М17 dev {m[f]:.4f} против B0 {m['B0']:.4f} ({100 * (1 - m[f] / m['B0']):+.2f} %). **Пометка: {PEEK}.**"
    c2 = u["c2"]
    ref = "" if u["accepted"] else " (справочно, для ASY: принятой цепочки нет)"
    k2 = (f" к2{ref} ({c2['n']} перестановок ℓ5 блоками по 22): p = {c2['p']:.3f}, не хуже F — {c2['n_le']} из {c2['n']}; к2 в (а)–(е) не входит, печатается рядом"
          + ("; **p к2 ≥ 0,10: при строгом чтении «p < 0,10» контроль к2 не пройден**." if c2["p"] >= 0.10 - 1e-12 else ".") if c2 else " к2 не считался.")
    return f"**Итог.** {txt}{k2} к1 (`C1k`) М17 dev {m['C1k']:.4f}. Ориентир цели {GOAL:.3f} — решение только по full."


def md_dev(u: dict, rows: dict, n: dict) -> list:
    sers = ["B0", "F", *u["rows"]]
    return ["## h = 22 (угол В1)", "", verdict(u, rows), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31, вход P5½ у {u['n_in']} строк. Пар dev В1 в реестре: {len(LD.registered())}; F ≡ B0 — {'да' if u['f_name'] == 'B0' else 'нет'}.", "",
            f"### 22.1 База B0 = {BASE}; М17 dev рядов цикла", R9.md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), "",
            f"### 22.2 R1 (а)–(е), p = 0,10 (DM по STAT_CARD): adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) М17 ≤ базы, (е) по точке лучше контролей; "
            f"p_holm_N — Холм m = {n['N']} (справочно); se_pct, mde_pct — SE разности и MDE = 2,123·SE в % от М17 базы (мощность критерия в точке просмотра, объявлено до счёта: ASY ≈ 0,39, DN ≈ 0,34 — доли, недостаточна)", R9.md(r1_table(u, rows, n["N"]), 4), "", R9.ctl_lines(rows), "",
            "### 22.3 Механизм (печатается всегда, в решение не входит): alt против base, p DM, SE и MDE", R9.md(mech_table(u), 4), "", marks_lines(u), "",
            "### 22.4 По годам (М17 года, dev)", R9.md(R9.years_table(u, sers), 4), "", "### 22.5 По бумагам (QLIKE dev): B0, F, разность %", R9.md(R9.tick_table(u), 4), "",
            "### 22.6 Годовые оценки κ (пул года Y: пары с датой t⁺ + 10 < 1.1.Y у DN, t⁺ < 1.1.Y у DN0 и DNp; 2017 — пула нет, ряд ≡ HS22)", R9.md(snaps_table(u), 4), ""]


def outputs(out_dir=IO.OUT, path=reestr.REESTR) -> dict:
    u = load_unit(out_dir)
    rows = rows_again(u)
    want = next((s for s in LD.ORDER if rows[s]["pass"]), "B0")
    if want != u["f_name"]:
        raise RuntimeError(f"решение по R1 ({want}) ≠ итог бегуна ({u['f_name']})")
    n = n_cycle(path)
    pmin = min(S.holm({nm: r["p_dm"] for nm, r in rows.items()}, n["N"]).values())
    body = ["# Гибрид (команда 4), цикл 11, угол В1, h = 22: ступени S1 (ASY½) и S2 (TS0-DN), счёт dev на шкале О", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)), DM — одна методика STAT_CARD; карточка `C11_CARD_h22_V1.md`; пары зарегистрированы до счёта "
            f"({n['время']}): {n['всего']}, N Холма В1 = {n['N']} (без B0 и G; В2 отдельно, (125)), N программы на момент регистрации = {n['программа']} (по положению в реестре; включает Г-пары Б и В2); "
            f"code_sha {n['code_sha']}, params_sha {n['params_sha']} (из записи регистрации). Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено); все числа SBER — потолок. "
            f"Принято на dev: {u['f_name'] if u['accepted'] else 'ничего'}. Точки — {PEEK}. Решение (125): S1 и S2 регистрировались при ожидаемом отказе. По Холму m = {n['N']} наименьший p_holm_N среди ступеней — {pmin:.3f}"
            + (" (ни одна ступень не значима по Холму)" if pmin >= 0.05 else "") + ". FIX не выпускается: выпуск — интегратор после независимой проверки.", "", DEVIATIONS, ""]
    body += md_dev(u, rows, n)
    return {"C11V1_DEV.md": "\n".join(body) + "\n", "C11V1_R1.csv": r1_table(u, rows, n["N"]).to_csv(index=False), "C11V1_MECH.csv": mech_table(u).to_csv(index=False),
            "C11V1_YEARS.csv": R9.years_table(u, ["B0", "F"]).to_csv(index=False), "C11V1_TICK.csv": R9.tick_table(u).to_csv(index=False), "C11V1_SNAPS.csv": snaps_table(u).to_csv(index=False)}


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
        from models_v2.gl3v.t4c11v import repf11
        out.update(repf11.outputs(chk))
    bad = R9.sync(out, chk, DOC)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
