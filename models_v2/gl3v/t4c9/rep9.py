"""Р7-K9, K9-4: отчёт `C9_DEV.md` (счёт dev цикла 9, шкала О) и таблицы `C9_R1.csv`, `C9_YEARS.csv`, `C9_TICK.csv`, `C9_SNAPS.csv`; full — `repf9.py` (`C9_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c9.rep9 --write [dev|full]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c9.rep9 --check [dev|full]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) пересчитывается заново по рядам единиц (`stat9.r1` с контролями карточек `ladder9.CTLS`), решение сверяется с итогом бегуна. Числа — исследовательские (шкала О);
окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок. N Холма — число пар dev цикла (27, по строкам `T4C9*` своей регистрации, № 178/215); N программы — по строке реестра
последней регистрации цикла (положение в файле), а не по живому концу реестра."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import io9 as IO, ladder9 as LD, stat9 as S

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C9"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
BASE = {1: "HH½ (гибрид h1 цикла 8, ряд единицы `T4C8H1`)", 5: "P5½ (принятая точка цикла 8, ряд единицы `T4C8H5`)", 22: "M22 (принятая точка цикла 8, ряд единицы `T4C8H22`)"}
S1 = {1: "HG1", 5: "F5c", 22: "HS22"}
PEEK = "исследовательская, после просмотра dev-диагностики Р7-ARH9 (точка видна до регистрации): первая цифра — потолок"
ROW_COLS = ["h", "slot", "name", "base", "m17_base", "m17_alt", "adv_pct", "years_better", "year_worst_pct", "years_better_active", "tickers_better", "p_dm", "p_old", "p_holm_N", "a", "b", "c", "d", "e42", "f_ctl",
            "pass", "reason"]


def load_unit(h: int, out=IO.OUT) -> dict:
    import pickle
    with open(IO.unit_path(h, out), "rb") as f:
        o = pickle.load(f)
    if IO.digest(o["u"]) != o["digest"]:
        raise ValueError(f"h{h}: digest единицы не сходится с содержимым")
    return o["u"]


def n_cycle(path=reestr.REESTR) -> dict:
    """Пары dev `T4C9*` и N программы на момент последней регистрации цикла (по положению строки в реестре; хвост реестра не влияет)."""
    rows = reestr.read(path)
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C9")]
    if not own:
        raise ValueError("цикл 9 не зарегистрирован")
    upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return {"всего": len(own), "программа": len(upto) + reestr.n_prior()}


def md(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"


def rows_again(u: dict) -> dict:
    """R1 заново по рядам единицы: ступень против своей базы и контролей карточки; расхождение с решением бегуна — отказ."""
    h, ser, out = u["h"], u["series"], {}
    for nm, r0 in u["rows"].items():
        base, ctls = LD.CTLS[h][nm]
        r = S.r1(u["key"], h, ser[base], ser[nm], {k: ser[k] for k in ctls}, True)
        r.update(slot=r0["slot"], name=nm, base=base, h=h)
        if r["pass"] != r0["pass"] or abs(r["m17_alt"] - r0["m17_alt"]) > 1e-15:
            raise RuntimeError(f"h{h} {nm}: пересчёт R1 ({r['pass']}) не совпал с бегуном ({r0['pass']})")
        out[nm] = r
    return out


def holm_all(rows_by_h: dict, n: int) -> dict:
    keys = [(h, nm) for h in sorted(rows_by_h) for nm in rows_by_h[h]]
    adj = stats.holm(np.asarray([rows_by_h[h][nm]["p_dm"] for h, nm in keys], float), n)
    return dict(zip(keys, map(float, adj)))


def r1_table(h: int, rows: dict, ph: dict) -> pd.DataFrame:
    out = [dict(h=h, slot=r["slot"], name=nm, base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], years_better=r["years_better"], year_worst_pct=100 * r["year_worst"],
                years_better_active=r["years_better_active"], tickers_better=r["tickers_better"], p_dm=r["p_dm"], p_old=r["p_old"], p_holm_N=ph[(h, nm)], a=r["a"], b=r["b"], c=r["c"], d=r["d"], e42=r["e42"],
                f_ctl=r["f_ctl"], **{"pass": r["pass"]}, reason=r["reason"]) for nm, r in rows.items()]
    return pd.DataFrame(out).reindex(columns=ROW_COLS)


def ctl_lines(rows: dict) -> str:
    out = []
    for nm, r in rows.items():
        c = "; ".join(f"{k}: М17 {v['m17']:.4f}, p DM {v['p']:.3f}, {'ступень не хуже по точке' if v['ok'] else 'ступень хуже по точке'}{', механизм — время (p < 0,10)' if v['time'] else ''}" for k, v in r["ctl"].items())
        out.append(f"- {nm} против {r['base']}: {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f} (старая методика {r['p_old']:.3f}, справочно); активные годы {r['active_years']}, лучше в {r['years_better_active']} из них; контроли — {c}; "
                   + ("прошла R1 (а)–(е)" if r["pass"] else f"не прошла: {r['reason']}"))
    return "\n".join(out)


def tables_of(u: dict, names: list):
    return tabs.tables(u["key"], {n: u["series"][n] for n in names}, "dev")


def years_table(u: dict, names: list) -> pd.DataFrame:
    return tables_of(u, names)["years"].assign(h=u["h"])[["h", "year", *names]]


def tick_table(u: dict) -> pd.DataFrame:
    t = tables_of(u, ["B0", "F"])["tick"]
    return t.assign(h=u["h"], delta_pct=100 * (t["F"] / t["B0"] - 1))[["h", "ticker", "B0", "F", "delta_pct"]]


def snaps_summary(u: dict) -> pd.DataFrame:
    out = []
    for nm, t in u["snaps"].items():
        d = t.assign(year=t["D"].str[:4])
        for y, g in d.groupby("year"):
            a = g[g["active"]]
            out.append(dict(h=u["h"], run=nm, year=y, months=len(g), pool_ok=len(a), point=int((a["lam"] > 0).sum()), d0=float(a["d0"].mean()) if len(a) else np.nan, d1=float(a["d1"].mean()) if len(a) else np.nan,
                            d2=float(a["d2"].mean()) if len(a) else np.nan))
    return pd.DataFrame(out, columns=["h", "run", "year", "months", "pool_ok", "point", "d0", "d1", "d2"])


def verdict(h: int, u: dict) -> str:
    m = {k: v["m17"] for k, v in u["scores"].items()}
    f = u["f_name"]
    if f == "B0":
        txt = f"ступень лестницы не принята: **F ≡ B0** ({BASE[h]}), М17 dev {m['B0']:.4f}; строки лестницы справочные."
    else:
        txt = f"**принят F = {f}** (R1 (а)–(е) против B0); М17 dev {m[f]:.4f} против B0 {m['B0']:.4f} ({100 * (1 - m[f] / m['B0']):+.2f} %). **Пометка: {PEEK}.**"
        if u["simplify"]:
            s = u["simplify"]
            txt += f" Упрощение (42) {s['exact']} → {s['name']}: потеря {s['loss_pct']:+.3f} %, верхняя граница 90 % {s['upper90_pct']:+.3f} % — {'прошло' if s['pass'] else 'не прошло'}."
    c2 = u["c2"]
    k2 = (f" к2 ({c2['n']} перестановок блоками по 22): p = {c2['p']:.3f}, не хуже F — {c2['n_le']} из {c2['n']}; к2 в (а)–(е) не входит, печатается рядом"
          + ("; **p к2 ≥ 0,10: при строгом чтении «p < 0,10» контроль к2 не пройден**." if c2["p"] >= 0.10 - 1e-12 else ".") if c2 else " к2 не считался (F ≡ B0).")
    mk = u["marks"]
    extra = ""
    if "time" in mk:
        extra += f" Пометка «время»: ступень против контроля «тот же уровень» p DM {mk['time']['p']:.3f} — {'время доказано (p < 0,10)' if mk['time']['proven'] else 'время не доказано (p ≥ 0,10)'}."
    if "m10" in mk:
        extra += f" Пометка M10: F5c против A1 (каскад без M10) p DM {mk['m10']['p']:.3f} — {'внутренняя M10-поправка h1 работает в h5' if mk['m10']['works'] else 'вклад M10-поправки не доказан'}."
    return f"**Итог.** {txt}{k2} к1 (`C1k`) М17 dev {m['C1k']:.4f}.{extra} Ориентир цели {GOAL[h]:.3f} — решение только по full."


def md_h(h: int, u: dict, rows: dict, ph: dict, n: dict) -> list:
    sers = ["B0", "F", *u["rows"]]
    cond = ("" if h != 5 or "F5cs" in u["rows"] else " Условные ступени F5cs, F5csp не считались (F5c не принята); их пары зарегистрированы, результата нет.")
    out = [f"## h = {h}", "", verdict(h, u), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31, вход другого горизонта у {u['n_in']} строк. Пар dev в реестре: {len(LD.registered(h))}.{cond}", "",
           f"### {h}.1 База B0 = {BASE[h]}; М17 dev рядов цикла", md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), "",
           f"### {h}.2 R1 (а)–(е), p = 0,10 (DM по STAT_CARD): adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) М17 ≤ базы, (е) по точке лучше контролей; "
           f"p_holm_N — Холм m = {n['всего']}, справочно", md(r1_table(h, rows, ph), 4), "", ctl_lines(rows), "",
           f"### {h}.3 По годам (М17 года, dev)", md(years_table(u, sers), 4), "", f"### {h}.4 По бумагам (QLIKE dev): B0, F, разность %", md(tick_table(u), 4), ""]
    if u["snaps"]:
        out += [f"### {h}.5 Процедура R (F5cs, F5csp): месяцев, допущенных по пулу (≥ 252 дат), месяцев с выбранной точкой, средние δ по состояниям σ", md(snaps_summary(u), 3), ""]
    return out


def outputs(out_dir=IO.OUT) -> dict:
    us = {h: load_unit(h, out_dir) for h in LD.HS}
    res = {h: rows_again(us[h]) for h in LD.HS}
    for h in LD.HS:
        want = S1[h] if res[h][S1[h]]["pass"] else "B0"
        if "F5cs" in res[h] and res[h]["F5cs"]["pass"]:
            want = "F5cs"
        if want != us[h]["f_name"]:
            raise RuntimeError(f"h{h}: решение по R1 ({want}) ≠ итог бегуна ({us[h]['f_name']})")
    n = n_cycle()
    ph = holm_all(res, n["всего"])
    acc = {h: us[h]["f_name"] for h in LD.HS}
    pmin = min(ph.values())
    body = ["# Гибрид (команда 4), цикл 9, h = 1, 5, 22: счёт dev на шкале О (поправка на календарь h1, каскад h1 → h5 → h22 без параметров, условное доверие по состоянию h5)", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)), DM — одна методика STAT_CARD; карточки `C9_CARD_h{{1,5,22}}.md`; пары зарегистрированы до счёта: "
            f"{n['всего']}, N Холма = {n['всего']}, N программы на момент регистрации = {n['программа']} (по положению в реестре). Выбор и счёт на одном dev, честной половины нет "
            f"(окно 2022–2025 просмотрено); все числа SBER — потолок. Принято на dev: " + (", ".join(f"h{h}: {f}" for h, f in acc.items() if f != "B0") or "ничего")
            + f". Точки — {PEEK}. По Холму m = {n['всего']} наименьший p_holm_N среди ступеней цикла — {pmin:.3f}" + (" (ни одна ступень не значима по Холму)" if pmin >= 0.05 else "")
            + ". FIX не выпускается: выпуск — интегратор после независимой проверки (V9).", ""]
    for h in LD.HS:
        body += md_h(h, us[h], res[h], ph, n)
    cat = lambda f: pd.concat([f(h) for h in LD.HS])  # noqa: E731
    return {"C9_DEV.md": "\n".join(body) + "\n", "C9_R1.csv": cat(lambda h: r1_table(h, res[h], ph)).to_csv(index=False), "C9_YEARS.csv": cat(lambda h: years_table(us[h], ["B0", "F"])).to_csv(index=False),
            "C9_TICK.csv": cat(lambda h: tick_table(us[h])).to_csv(index=False), "C9_SNAPS.csv": pd.concat([snaps_summary(us[h]) for h in LD.HS]).to_csv(index=False)}


def sync(out: dict, check: bool, doc=DOC) -> list:
    """check — только чтение; иначе пишет новые файлы, существующий с иным содержимым — в список расхождений (перезаписи нет)."""
    bad = []
    for name, s in out.items():
        p = doc / name
        old = p.read_text(encoding="utf-8") if p.exists() else None
        if old is None and not check:
            p.write_text(s, encoding="utf-8")
        elif old != s:
            bad.append(name)
    return bad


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
        from models_v2.gl3v.t4c9 import repf9
        out.update(repf9.outputs(chk))
    bad = sync(out, chk)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
