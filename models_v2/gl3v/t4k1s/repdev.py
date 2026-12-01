"""Р8d-K1S: отчёт dev ступени K1s — `K1S_R1.csv`, `K1S_YEARS.csv`, `K1S_DEV.md` (генератор; все числа — из рядов `T4K1SH{h}.*.dev` и записей реестра; `rep --check` только читает).

Шапка: «K1 (по дате рекомендации) — дефект PIT, заменён K1s», статус, раскрытие (114), sha кода и входов **из записей реестра** (не из живого кода: закрытая проверка не зависит от правок после регистрации, № 178/215/222).
N цикла — свои строки `T4K1SH*` scope dev. MDE — `stat.r11_calc.mde_pct`, α = 0,10. Для h с 0 строк слоя статистики не определены (ряд = база побитно) — «—»."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, reestr
from models_v2.gl3v.stat import r11_calc as RC
from models_v2.gl3v.t4 import c1_data as D1
from models_v2.gl3v.t4k1 import inp
from models_v2.gl3v.t4k1s import dec, io as IO, ladder as LD, reg as RG

DOC = RG.DOC


def f(x, n=2) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}".replace(".", ",")


def reg_rows(path=reestr.REESTR) -> dict:
    return {(r["id"], r["h"]): r for r in reestr.read(path) if r["kind"] == "reg" and r["id"].startswith(RG.PREFIX)}


def sha_series(h: int, ids) -> str:
    m = hashlib.sha256()
    for i in ids:
        m.update(hashlib.sha256(IO.path_of(h, i, "dev").read_bytes()).hexdigest().encode())
    return m.hexdigest()[:12]


def _m17(key, lnf) -> float:
    L = evalq.align({"s": D1.series(key, lnf)})
    return float(M17.m17(M17.per_ticker(L, ["s"], D1.DEV_YEARS))["s"])


def _ref(key, r) -> dict:
    b = inp.seed_m17(key, [np.exp(x) for x in r["lnf0"]])
    a = inp.seed_m17(key, [np.exp(x) for x in r["lnf"]])
    return dict(base=b, k1=a, adv=100 * (1 - a / b))


def unit(h: int) -> dict:
    u = IO.load_dev(h)
    key, ser = u["key"], u["ser"]
    n_rows = int((u["g2"]["K1"] > 0).sum())
    x = dec.r1(h, key, ser, n_rows)
    if n_rows > 0:
        L = evalq.align({"a": D1.series(key, ser["K1"]), "b": D1.series(key, ser["B0"])})
        x["mde"] = RC.mde_pct(L, h, x["m17_base"], m=1)
    else:
        x["mde"] = dict(mde50_pct=float("nan"), mde80_pct=float("nan"))
    names = ["B0", "K1", "K1m1", "K1p1", "K1p"]
    ms = {k: _m17(key, ser[k]) for k in names}
    x["m17_base"], x["m17_alt"] = ms["B0"], ms["K1"]
    x["adv"] = 1 - ms["K1"] / ms["B0"]
    return dict(h=h, u=u, r1=x, m17=ms, years=dec.years_table(key, ser, names), ticks=dec.tick_table(key, ser, names), n_rows=n_rows,
                simple=None if not u["simple"] else (_m17(key, u["simple"]["lb0"]), _m17(key, u["simple"]["lnf"])), refs={n: _ref(key, r) for n, r in u["refs"].items()})


def r1_table(us: list) -> pd.DataFrame:
    rows = []
    for v in us:
        x, h = v["r1"], v["h"]
        p = {k: v["u"]["perm"][k]["p"] for k in LD.PERM}
        rows.append(dict(h=h, base=inp.base_ids(h, "main")[0], n_rows_gap=x["n_rows_gap"], m17_base=x["m17_base"], m17_k1s=x["m17_alt"], adv_pct=100 * x["adv"],
                         years_better=x["years_better"], worst_year_pct=100 * x["year_worst"], tickers_better=x["tickers_better"], p_dm=x["p_dm"], T=x["T"], lag=x["lag"],
                         a=x["a"], b=x["b"], c=x["c"], d=x["d"], e42=x["e42"], f_card=x["f_ctl_card"], executed=x["executed"], pass_card=x["pass_card"], reason=x["reason_card"],
                         **{f"m17_{k}": v["m17"][k] for k in ("K1m1", "K1p1", "K1p")}, **{f"p_dm_{k}": x["ctl"][k]["p"] for k in LD.CTLS}, p_C2k=p["C2k"], p_CTk=p["CTk"],
                         mde50_pct=x["mde"]["mde50_pct"], mde80_pct=x["mde"]["mde80_pct"]))
    return pd.DataFrame(rows)


def years_frame(us: list) -> pd.DataFrame:
    return pd.concat([v["years"].assign(h=v["h"]) for v in us], ignore_index=True)


def build(path=reestr.REESTR, us: list | None = None) -> dict:
    us = [unit(h) for h in LD.HS] if us is None else us
    R = r1_table(us)
    reg = reg_rows(path)
    one = reg[("T4K1SH1.K1", "1")]
    n_dev = sum(1 for r in reg.values() if r["scope"] == "dev")
    yn = lambda b: "да" if b else "нет"  # noqa: E731
    md = ["# K1S_DEV — ступень K1s (строгая замена K1: событие входит, только если утверждено собранием к d), лист Р8d-K1S, dev 2018–2021",
          "",
          "**K1 (по дате рекомендации) — дефект PIT, заменён K1s** (толкование (133); `K1_ZAMENA.md`). Прежние `K1_DEV.md`, `K1_FULL.md` не правились и не цитируются.",
          "",
          "Статус: разработка (dev, t⁺ ≤ 31.12.2021), исследовательская; первая цифра — потолок; параметров слоя 0; выбор — только по dev. Карточка — `K1S_CARD.md`.",
          f"Раскрытие (114): {LD.DISCLOSE}.",
          f"Регистрация до счёта: {n_dev} пар dev (`T4K1SH*`), code_sha `{one['code_sha'][:12]}`, params_sha `{one['params_sha'][:12]}` (из записи реестра, {one['time']}). N цикла K1s = {n_dev}.",
          "Шкала О, М17 = среднее QLIKE по 17 бумагам; плюс — K1s лучше базы. Проценты, не bps.",
          "",
          "## 1. R1: K1s против базы гибрида",
          "",
          "| h | база | строк t⁺ = гэп | М17 база | М17 K1s | Δ, % | лет лучше из 5 | худший год, % | бумаг лучше из 17 | p DM | (а) | (б) | (в) | (г) | (д) | (е) | исполняется | принято |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        md.append(f"| {r.h} | {r.base} | {r.n_rows_gap} | {f(r.m17_base, 5)} | {f(r.m17_k1s, 5)} | {f(r.adv_pct)} | {r.years_better} | {f(r.worst_year_pct)} | {r.tickers_better} | {r.p_dm:.2e} | "
                  f"{yn(r.a)} | {yn(r.b)} | {yn(r.c)} | {yn(r.d)} | {yn(r.e42)} | {yn(r.f_card)} | {yn(r.executed)} | **{yn(r.pass_card)}** |")
    md += ["", "Причины непринятия: " + "; ".join(f"h{r.h}: {r.reason or 'нет'}" for r in R.itertuples()) + ".",
           "Порог «строк t⁺ = гэп ≥ 100» объявлен до счёта (`K1_CARD.md` разд. 5) и **не менялся после просмотра**: h5 даёт 99 строк (Δ при этом показана, но ступень не исполняется), h22 — 0. Решение о пороге — класс A. "
           "При n = 0 столбцы (а)–(е) не определены и показаны «нет», статистики — «—»/nan.", "",
           "## 2. Контроли (М17 dev; K1s должен быть лучше каждого)", "",
           "| h | K1s | K1m1 (−1 сессия) | K1p1 (+1) | K1p (+10 своей бумаги) | p DM K1s против K1m1 / K1p1 / K1p | C2k p | CTk p |", "|---|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        md.append(f"| {r.h} | {f(r.m17_k1s, 5)} | {f(r.m17_K1m1, 5)} | {f(r.m17_K1p1, 5)} | {f(r.m17_K1p, 5)} | {r.p_dm_K1m1:.1e} / {r.p_dm_K1p1:.1e} / {r.p_dm_K1p:.1e} | {f(r.p_C2k, 3)} | {f(r.p_CTk, 3)} |")
    md += ["", "C2k и CTk — 19 перестановок (seed 1…19), p = (1 + #{М17 перестановки ≤ М17 K1s})/20; при 0 строк слоя все перестановки равны базе, p = 1. В решение R1 не входят.", "",
           "## 3. Мощность dev: эффект и MDE (α = 0,10, `stat.r11_calc.mde_pct`)", "", "| h | Δ, % | MDE(0,5), % | MDE(0,8), % |", "|---|---|---|---|"]
    md += [f"| {r.h} | {f(r.adv_pct)} | {f(r.mde50_pct)} | {f(r.mde80_pct)} |" for r in R.itertuples()]
    md += ["", "## 4. Простая версия гибрида и справочно «модель + K1s» (в решение не входят)", "", "| h | ряд | М17 без K1s | М17 с K1s | Δ, % |", "|---|---|---|---|---|"]
    for v in us:
        if v["simple"]:
            md.append(f"| {v['h']} | простая {v['u']['simple']['base']} | {f(v['simple'][0], 5)} | {f(v['simple'][1], 5)} | {f(100 * (1 - v['simple'][1] / v['simple'][0]))} |")
        for n, r in v["refs"].items():
            md.append(f"| {v['h']} | {n} (точная версия) | {f(r['base'], 5)} | {f(r['k1'], 5)} | {f(r['adv'])} |")
    md += ["", "Слой над самостоятельной моделью применяется к каждому зерну; потери усредняются по зёрнам (№ 221).", "",
           "## 5. Раскрытия", "",
           "- **Дата утверждения:** в репозитории её нет (свод хранит только рекомендацию СД); берётся верхняя граница по закону — реестр − 10 дней (ст. 42 п. 3 закона об АО). Событий без даты реестра 0. Откат — дата собрания из первичного раскрытия, когда она будет в своде.",
           f"- Строк t⁺ = гэп на dev: " + " / ".join(f"h{r.h} — {r.n_rows_gap}" for r in R.itertuples()) + " (прежний K1: 118 / 118 / 117). Строгий набор событий тот же (164 на dev).",
           "- Остаточное допущение: перенос реестра после d виден только на full (TATN 2024), на dev не проверяется.",
           "- Единицы VTBR, строгий набор Д8 (7 событий только агрегаторов), MGNT 2021-12-31 — как в K1 (`K1_DEV.md` разд. 5).",
           "- Ряды (sha первых 12 знаков): " + "; ".join(f"h{h}: {sha_series(h, ('K1', 'K1m1', 'K1p1', 'K1p'))}" for h in LD.HS) + "."]
    return {"K1S_DEV.md": "\n".join(md) + "\n", "K1S_R1.csv": R.to_csv(index=False, float_format="%.10g"), "K1S_YEARS.csv": years_frame(us).to_csv(index=False, float_format="%.10g")}
