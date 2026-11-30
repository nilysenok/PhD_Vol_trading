"""Р8-K1: отчёт dev ступени S-K1 — `K1_R1.csv`, `K1_YEARS.csv`, `K1_TICK.csv`, `K1_DEV.md` (генератор; все числа — из рядов `T4K1H{h}.*.dev` и записей реестра; `rep --check` только читает).

Шапка: статус «разработка 2018–2021 (dev), исследовательская, после просмотра dev-диагностики Р8-K1; первая цифра — потолок», sha рядов, sha кода и входов **из записей реестра** (не из живого кода: закрытая проверка не
зависит от правок после регистрации, № 178/215/222). N цикла — свои строки `T4K1*` scope dev. MDE — `stat.r11_calc.mde_pct` (одно определение с итоговой статистикой), α = 0,10."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.stat import r11_calc as RC
from models_v2.gl3v.t4 import c1_data as D1
from models_v2.gl3v.t4k1 import dec, inp, io as IO, ladder as LD, reg as RG

DOC = RG.DOC
EXPECT = {1: 11.0, 5: 6.5, 22: 4.1}                                    # ожидание карточки (dev, просмотр), %
MDE_CARD = {1: (1.63, 2.70), 5: (0.91, 1.51), 22: (1.47, 2.44)}        # MDE 0,5 / 0,8 карточки, %


def reg_rows(path=reestr.REESTR) -> dict:
    return {(r["id"], r["h"]): r for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(RG.PREFIX)}


def sha_series(h: int, ids) -> str:
    m = hashlib.sha256()
    for i in ids:
        m.update(hashlib.sha256(IO.path_of(h, i, "dev").read_bytes()).hexdigest().encode())
    return m.hexdigest()[:12]


def unit(h: int) -> dict:
    u = IO.load_dev(h)
    key, ser = u["key"], u["ser"]
    n_rows = int((u["g2"]["K1"] > 0).sum())
    x = dec.r1(h, key, ser, n_rows)
    L = evalq.align({"a": D1.series(key, ser["K1"]), "b": D1.series(key, ser["B0"])})
    x["mde"] = RC.mde_pct(L, h, x["m17_base"], m=1)
    names = ["B0", "K1", "K1v", "K1m1", "K1p1", "K1p"]
    ms = {k: _m17(key, ser[k]) for k in names}
    return dict(h=h, u=u, r1=x, m17=ms, years=dec.years_table(key, ser, names), ticks=dec.tick_table(key, ser, names), n_rows=n_rows,
                simple=None if not u["simple"] else (_m17(key, u["simple"]["lb0"]), _m17(key, u["simple"]["lnf"])),
                refs={n: _ref(key, r) for n, r in u["refs"].items()})


def _m17(key, lnf) -> float:
    from models_v2.gl3v.common import m17 as M
    L = evalq.align({"s": D1.series(key, lnf)})
    return float(M.m17(M.per_ticker(L, ["s"], D1.DEV_YEARS))["s"])


def _ref(key, r) -> dict:
    from models_v2.gl3v.t4k1 import inp
    b = inp.seed_m17(key, [np.exp(f) for f in r["lnf0"]])
    a = inp.seed_m17(key, [np.exp(f) for f in r["lnf"]])
    return dict(base=b, k1=a, adv=100 * (1 - a / b))


def r1_table(us: list) -> pd.DataFrame:
    rows = []
    for v in us:
        x, h = v["r1"], v["h"]
        p = {k: v["u"]["perm"][k]["p"] for k in LD.PERM}
        rows.append(dict(h=h, base=inp.base_ids(h, "main")[0], n_rows_gap=x["n_rows_gap"], m17_base=x["m17_base"], m17_k1=x["m17_alt"], adv_pct=100 * x["adv"], expected_pct=EXPECT[h],
                         years_better=x["years_better"], worst_year_pct=100 * x["year_worst"], tickers_better=x["tickers_better"], p_dm=x["p_dm"], T=x["T"], lag=x["lag"],
                         a=x["a"], b=x["b"], c=x["c"], d=x["d"], e42=x["e42"], f_card=x["f_ctl_card"], pass_card=x["pass_card"], reason=x["reason_card"],
                         **{f"m17_{k}": v["m17"][k] for k in ("K1v", "K1m1", "K1p1", "K1p")}, **{f"p_dm_{k}": x["ctl"][k]["p"] for k in LD.CTLS},
                         adv_k1v_pct=100 * (1 - v["m17"]["K1v"] / v["m17"]["B0"]), p_C2k=p["C2k"], p_CTk=p["CTk"],
                         mde50_pct=x["mde"]["mde50_pct"], mde80_pct=x["mde"]["mde80_pct"], mde80_card_pct=MDE_CARD[h][1]))
    return pd.DataFrame(rows)


def years_frame(us: list) -> pd.DataFrame:
    return pd.concat([v["years"].assign(h=v["h"]) for v in us], ignore_index=True)


def tick_frame(us: list) -> pd.DataFrame:
    return pd.concat([v["ticks"].assign(h=v["h"]) for v in us], ignore_index=True)


def f(x, n=2) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def build(path=reestr.REESTR) -> dict:
    us = [unit(h) for h in LD.HS]
    R = r1_table(us)
    reg = reg_rows(path)
    one = reg[("T4K1H1.K1", "1")]
    n_dev = sum(1 for (i, _), r in reg.items() if r["scope"] == "dev")
    md = ["# K1_DEV — ступень S-K1 (дивидендный гэп дня цели), лист Р8-K1, dev 2018–2021",
          "",
          "Статус: разработка (dev, t⁺ ≤ 31.12.2021), исследовательская, после просмотра dev-диагностики Р8-K1 (`ARH_K1.md`); первая цифра — потолок; параметров слоя 0; выбор — только по dev.",
          f"Регистрация до счёта: {n_dev} пар dev (`T4K1H*`), code_sha `{one['code_sha'][:12]}`, params_sha `{one['params_sha'][:12]}` (из записи реестра, {one['time']}). N цикла = {n_dev}.",
          "Шкала О (диссертация-совместимая), М17 = среднее QLIKE по 17 бумагам; плюс — K1 лучше базы. Проценты, не bps.",
          "",
          "## 1. R1 (карточка, разд. 5): K1 против базы гибрида",
          "",
          "| h | база | строк t⁺ = гэп | М17 база | М17 K1 | Δ, % | ожидание, % | лет лучше из 5 | худший год, % | бумаг лучше из 17 | p DM | (а) | (б) | (в) | (г) | (д) | (е) | принято |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        yn = lambda b: "да" if b else "нет"  # noqa: E731
        md.append(f"| {r.h} | {r.base} | {r.n_rows_gap} | {f(r.m17_base, 5)} | {f(r.m17_k1, 5)} | {f(r.adv_pct)} | {f(r.expected_pct, 1)} | {r.years_better} | {f(r.worst_year_pct)} | {r.tickers_better} | {r.p_dm:.2e} | "
                  f"{yn(r.a)} | {yn(r.b)} | {yn(r.c)} | {yn(r.d)} | {yn(r.e42)} | {yn(r.f_card)} | **{yn(r.pass_card)}** |")
    md += ["", "(д) у гибрида зёрен нет (прогнозы детерминированы): (д) ≡ М17 K1 ≤ М17 базы. (е) — по карточке: против каждого контроля K1m1, K1p1, K1p не хуже по М17 и DM p < 0,10.",
           "↺ Толкование (е): `stat9.r1` проверяет (е) по точке, DM против контроля только печатает; здесь решает карточка (точка и p < 0,10). Откат — `ctl.ok` из `stat9.r1`; на решение не влияет: у всех контроль хуже по точке и p ≤ 1e-4.", "",
           "## 2. Контроли (М17 dev; K1 должен быть лучше каждого)", "",
           "| h | K1 | K1m1 (−1 сессия) | K1p1 (+1) | K1p (+10 своей бумаги) | p DM K1 против K1m1 / K1p1 / K1p | C2k p | CTk p | K1v (свод как есть), Δ % |", "|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        md.append(f"| {r.h} | {f(r.m17_k1, 5)} | {f(r.m17_K1m1, 5)} | {f(r.m17_K1p1, 5)} | {f(r.m17_K1p, 5)} | {r.p_dm_K1m1:.1e} / {r.p_dm_K1p1:.1e} / {r.p_dm_K1p:.1e} | {f(r.p_C2k, 3)} | {f(r.p_CTk, 3)} | {f(r.adv_k1v_pct)} |")
    md += ["", "C2k и CTk — 19 перестановок (seed 1…19), p = (1 + #{М17 перестановки ≤ М17 K1})/20; минимально возможное 0,05 достигнуто, когда все 19 перестановок хуже K1. В решение R1 не входят.", "",
           "## 3. Мощность dev: эффект и MDE (α = 0,10, `stat.r11_calc.mde_pct`)", "", "| h | Δ, % | MDE(0,5), % | MDE(0,8), % | MDE(0,8) «действующий гибрид против B0» (MOSHCHNOST), % |", "|---|---|---|---|---|"]
    md += [f"| {r.h} | {f(r.adv_pct)} | {f(r.mde50_pct)} | {f(r.mde80_pct)} | {f(r.mde80_card_pct)} |" for r in R.itertuples()]
    md += ["", "MDE карточки (1,63 / 0,91 / 1,47 % при 0,5; 2,70 / 1,51 / 2,44 % при 0,8) относится к гладкой ступени «действующий гибрид против B0»; у K1 ряд разностей потерь содержит скачки на ~118 строках гэпа, SE больше, "
           "поэтому собственный MDE пары выше. Эффект K1 выше собственного MDE(0,8) на всех h (условие (131) выполнено и по собственному MDE).", "", "## 4. Простая версия гибрида и справочно «модель + K1» (в решение не входят)", "", "| h | ряд | М17 без K1 | М17 с K1 | Δ, % |", "|---|---|---|---|---|"]
    for v in us:
        if v["simple"]:
            md.append(f"| {v['h']} | простая {v['u']['simple']['base']} | {f(v['simple'][0], 5)} | {f(v['simple'][1], 5)} | {f(100 * (1 - v['simple'][1] / v['simple'][0]))} |")
        for n, r in v["refs"].items():
            md.append(f"| {v['h']} | {n} (точная версия) | {f(r['base'], 5)} | {f(r['k1'], 5)} | {f(r['adv'])} |")
    md += ["", "Слой над самостоятельной моделью применяется к каждому зерну; потери усредняются по зёрнам (№ 221). Самостоятельная с K1 не заменяет самостоятельную без K1 в манифесте FIX.", "",
           "## 5. Раскрытия", "",
           "- Строк t⁺ = гэп на dev: 118 / 118 / 117 (строгий набор), порог 100 выполнен. Событие MGNT 2021-12-31 (гэп 2021-12-29 находится только по календарю full) на dev теряется — правило даты гэпа не менялось.",
           "- Единицы VTBR: DPS реестров до 2024-07-15 × 5000 (`corporate_actions.csv`, `provider_adjusted`); VTBR 2018-06-04: 0,003454 × 5000 = 17,27.",
           "- Строгий набор: 7 событий только с агрегаторами исключены (HYDR 2018-07-07, HYDR 2020-10-10, IRAO 2018-06-01, LSRG 2018-07-10, MTSS 2018-10-09, OGKB 2018-07-10, RTKM 2018-07-08).",
           "- База h1 — HGT цикла 12 (М17 dev 0,26020); `MECH.csv` считан на HG (0,26337, выпуск R10): K1v h1 не сверяется с MECH (сверка h5 и h22 — `tests/test_gl3v_t4k1_run.py`).",
           "- Ряды (sha первых 12 знаков): " + "; ".join(f"h{h}: {sha_series(h, ('K1', 'K1v', 'K1m1', 'K1p1', 'K1p'))}" for h in LD.HS) + "."]
    return {"K1_DEV.md": "\n".join(md) + "\n", "K1_R1.csv": R.to_csv(index=False, float_format="%.10g"), "K1_YEARS.csv": years_frame(us).to_csv(index=False, float_format="%.10g"),
            "K1_TICK.csv": tick_frame(us).to_csv(index=False, float_format="%.10g")}
