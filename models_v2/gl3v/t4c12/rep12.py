"""Р7-C12, K12-5: отчёт `C12_DEV.md` (счёт dev цикла 12, шкала О) и таблицы `C12_R1.csv`, `C12_SIMP.csv`, `C12_MECH.csv`, `C12_YEARS.csv`, `C12_TICK.csv`, `C12_SNAPS.csv`; full — `repf12.py` (`C12_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c12.rep12 --write [dev|full|v2]   пишет только новые файлы; файл есть с иным содержимым — отказ; v2 — исправление по VERIFY_C12 (`C12_DEV_V2.md`, `C12_FULL_V2*`, Р8-R11)
  python3 -W ignore -m models_v2.gl3v.t4c12.rep12 --check [dev|full|v2]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) и (42) пересчитываются заново по рядам единиц, решения сверяются с итогом бегуна (`io12.decide_again`); sha кода и карточек в шапке — из ЗАПИСИ регистрации в реестре, не из живого модуля (№ 230 а).
Закрытая проверка не читает живой FIX (классы № 178, 215, 222): источники — ряды единиц цикла и строки реестра цикла; N Холма — `reg12.n_own` (пары цикла без B0, с Г-парами, (114)) по своим строкам; N программы — по положению последней регистрации цикла.
Числа — исследовательские (шкала О): окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок."""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import rep10 as R10, stat10 as S10
from models_v2.gl3v.t4c12 import io12 as IO, ladder12 as LD, reg12 as RG, repf12v2 as V2, stat12 as S
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c9 import rep9 as R9

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C12"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
BASE = {1: "HG (C10: ln HH½ + деревья над 13 признаками, `T4C10H1`)", 5: "F5c (принятая точка цикла 9)", 22: "HS22 (⅔ ln M22 + ⅓ ln P5½, `T4C9H22`)"}
PEEK = "исследовательская, после просмотра dev-диагностики Р7-ARH12 (точка и вход ℓ5 выбраны после просмотра шести вариантов, ARH12 разд. 6): первая цифра — потолок"
SIMP_BASE = {1: {"HGTMb": "HGT", "HGMb": "B0"}, 5: {"F5s": "B0"}, 22: {"HS22s": "B0", "HS22ss": None}}                 # None — точная после шага 7
DEVIATIONS = ("↺ отступления и толкования (раскрыты до выводов): (1) автор кода и тестировщик — один исполнитель (отдельной роли тестировщика нет); независимая проверка — отдельным листом; "
              "(2) `walk12.walk_g` — копия `walk10.walk_g` с аргументом `params` (нужны монотонные ограничения HGTMb/HGMb; `walk10`, `GBM_P` не правились и не подменялись), на 13 входах побитно равна `walk10` (вложение 1, проверяется при каждом счёте); "
              "(3) контроль к1 (`C1k`) для h1 — тот же дизайн HGT при ℓ5 ≡ 0 (в C10 функции к1 для h1 нет; толкование «ничего не знающий вход»); (4) (42) решает функция проекта `stat9.simplify` "
              "(потеря М17 ≤ 0,5 % и верхняя граница 90 % ≤ 1,0 %, пулированный блочный бутстрап `stats.boot_ci`); граница ARH12 (бутстрап М17 по бумагам, блок L = h − 1 + ⌈4(T/100)^{2/9}⌉) печатается рядом как `upper90_ref`, на решение не влияет; "
              "(5) N Холма — число пар цикла без B0 по строкам реестра (`reg12.n_own` = 13, с тремя Г-парами, (114)); отдельного ключа `T4C12.registered` нет; (6) включение года — пул ≥ 200 дат (как C10, не 252); "
              "(7) ℓ5 на последних 4 датах dev (68 строк) — из столбца прогноза `lnf` ряда `T4C8H5.F.full_h5` с датами ≤ 2021-12-31 ((128): только date, ticker, lnf; цели не читались); "
              "(8) HGTL и HGTp: до 60 (HGTL) и 252 (HGTp) строк бумаги вход NaN — деревья LightGBM обрабатывают пропуск как отсутствующее значение (не 0 и не ffill, Д4).")


def n_cycle(path=reestr.REESTR) -> dict:
    """Пары dev `T4C12*`, N Холма и N программы на момент последней регистрации цикла (по положению строки; хвост реестра не влияет)."""
    rows = reestr.read(path)
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C12")]
    if not own:
        raise ValueError("цикл 12 не зарегистрирован")
    upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    first = rows[own[0]]
    return {"всего": len(own), "N": RG.n_own(path), "программа": len(upto) + reestr.n_prior(), "code_sha": first["code_sha"][:12], "params_sha": first["params_sha"][:12], "время": first["time"]}


def base_of(u: dict, nm: str) -> str:
    """Точная версия, против которой простая `nm` проверяется по (42); для HS22ss — точная после шага 7 (`u['exact']`)."""
    return SIMP_BASE[u["h"]][nm] or u["exact"]


def rows_again(u: dict) -> dict:
    """R1 (h1: HGT против B0 с контролями HGTp, HGTL) и решения (42) заново по рядам единицы; расхождение с бегуном — отказ."""
    h, ser, out = u["h"], u["series"], {}
    if h == 1:
        base, ctls = LD.R1_CTLS[1]["HGT"]
        r = S10.r1_row({"key": u["key"], "h": 1}, ser, "HGT", base, ctls, True, u["rows"]["HGT"]["slot"])
        if r["pass"] != u["rows"]["HGT"]["pass"] or abs(r["m17_alt"] - u["rows"]["HGT"]["m17_alt"]) > 1e-15:
            raise RuntimeError("h1 HGT: пересчёт R1 не совпал с бегуном")
        out["HGT"] = r
    for nm, s0 in u["simp"].items():
        b = base_of(u, nm)
        s = S.simp(u["key"], h, ser[b], ser[nm])
        if s["pass"] != s0["pass"] or abs(s["loss_pct"] - s0["loss_pct"]) > 1e-9:
            raise RuntimeError(f"h{h} {nm}: пересчёт (42) не совпал с бегуном")
    if IO.decide_again(u) != (u["exact"], u["simple"], u["accepted"]):
        raise RuntimeError(f"h{h}: решение по рядам не совпало с итогом бегуна")
    return out


def simp_table(u: dict) -> pd.DataFrame:
    h, out = u["h"], []
    for nm, s in u["simp"].items():
        b = base_of(u, nm)
        out.append(dict(h=h, simple=nm, exact=b, m17_exact=u["scores"][b]["m17"], m17_simple=u["scores"][nm]["m17"], loss_pct=s["loss_pct"], upper90_pct=s["upper90_pct"], upper90_ref=s["upper90_ref"], **{"pass": bool(s["pass"])}))
    return pd.DataFrame(out)


def mech_table(u: dict) -> pd.DataFrame:
    h, out = u["h"], []
    for k, c in u["mech"].items():
        a, b = k.split("|")
        out.append(dict(h=h, alt=a, base=b, m17_base=c["m17_base"], m17_alt=c["m17_alt"], adv_pct=100 * c["adv"], p_dm=c["p_dm"], se_pct=c["se_pct"], mde_pct=c["mde_pct"], T=c["T"]))
    return pd.DataFrame(out)


def verdict(h: int, u: dict, rows: dict, ver: bool = False) -> str:
    m = {k: v["m17"] for k, v in u["scores"].items()}
    ex, sp = u["exact"], u["simple"]
    txt = f"точная версия **{ex}** (М17 dev {m[ex]:.4f} против B0 {m['B0']:.4f}, {100 * (1 - m[ex] / m['B0']):+.2f} %), простая **{sp}** (М17 {m[sp]:.4f}); цель {GOAL[h]:.3f}, "
    txt += f"разница точной с целью {100 * (m[ex] / GOAL[h] - 1):+.1f} %. Решения по dev; цель проверяется только по full."
    if h == 1:
        r = rows["HGT"]
        txt = (f"HGT {'принят' if u['accepted'] else 'не принят'} (R1 (а)–(е) против HG): {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.4f}" + ("" if u["accepted"] else f"; не прошёл: {r['reason']}") + ". " + txt
               + (f" Контроль к1 (`C1k`, ℓ5 ≡ 0) вырожден: М17 {m['C1k']:.4f} = B0 (HG) {m['B0']:.4f} побитно (ℓ5 ≡ 0 ≡ HG); вклад ℓ5 доказывают к2 и сдвиг 252 (`HGTp`), не к1." if ver
                  else f" к1 (`C1k`, ℓ5 ≡ 0) М17 {m['C1k']:.4f}."))
        c2 = u["c2"]
        txt += (f" к2 ({c2['n']} перестановок блоками по {c2['block']}): p = {c2['p']:.3f}, не хуже HGT — {c2['n_le']} из {c2['n']}; к2 в (а)–(е) не входит, печатается рядом"
                + ("; **p к2 ≥ 0,10: при строгом чтении «p < 0,10» контроль к2 не пройден**." if c2["p"] >= 0.10 - 1e-12 else "."))
    return f"**Итог.** {txt} **Пометка: {PEEK}.** {LD.POWER_NOTE[h]}."


def md_h(h: int, u: dict, rows: dict, n: dict, ver: bool = False) -> list:
    sers = ["B0", "F", *[k for k in u["series"] if k in LD.IDS[h] and k not in ("B0", "G")]]
    sn = pd.concat([R10.snaps_table(u)]) if u["snaps"] else pd.DataFrame()
    out = [f"## h = {h}", "", verdict(h, u, rows, ver), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31, вход другого горизонта у {u['n_in']} строк. Пар dev в реестре: {len(LD.registered(h))} (Г-пара — без числа).", "",
           f"### {h}.1 База B0 = {BASE[h]}; М17 и D1 dev рядов цикла", R9.md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), ""]
    if rows:
        out += [f"### {h}.2 R1 (а)–(е), p = 0,10 (DM по STAT_CARD): adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) М17 ≤ базы, (е) по точке лучше контролей; "
                f"p_holm_N — Холм m = {n['N']}; se_pct, mde_pct — SE и MDE = 2,123·SE", R9.md(R10.r1_table(u, rows, n["N"]), 4), "", R9.ctl_lines(rows), ""]
    out += [f"### {h}.3 Упрощение по (42): потеря М17 к точной ≤ 0,5 % и верхняя граница 90 % ≤ 1,0 % (решает `upper90_pct`; `upper90_ref` — граница ARH12, справочно)", R9.md(simp_table(u), 4), "",
            f"### {h}.4 Механизм (печатается всегда, в решение не входит): alt против base, p DM, SE и MDE", R9.md(mech_table(u), 4), "",
            f"### {h}.5 По годам (М17 года, dev)", R9.md(R9.years_table(u, sers), 4), "", f"### {h}.6 По бумагам (QLIKE dev): B0, F, разность %", R9.md(R9.tick_table(u), 4), ""]
    if len(sn):
        out += [f"### {h}.7 Процедура R по годам (пул ≥ 200 дат; точка — число деревьев, 0 — g ≡ 0; blocks_won — выигранных блоков из 3)", R9.md(sn, 3), ""]
    return out


def outputs(out_dir=IO.OUT, path=reestr.REESTR, ver: bool = False) -> dict:
    """Файлы dev; `ver` — только `C12_DEV_V2.md` (исправление по VERIFY_C12: формулировка о контроле к1 и раздел в конце; числа и таблицы те же, CSV не дублируются)."""
    us = {h: IO.load(h, out_dir) for h in LD.HS}
    res = {h: rows_again(us[h]) for h in LD.HS}
    n = n_cycle(path)
    p1 = res[1]["HGT"]["p_dm"]
    hp = S10.holm({"HGT": p1}, n["N"])["HGT"]
    body = ["# Гибрид (команда 4), цикл 12, h = 1, 5, 22: вход ℓ5 (разность P5½ − HH½) в деревья h1 и упрощения F5s, HS22s, HGTMb; счёт dev на шкале О", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)), DM — одна методика STAT_CARD; карточка `C12_CARD.md`; пары зарегистрированы до счёта ({n['время']}): "
            f"{n['всего']} (из них 3 Г-пары — диагностика, посчитана до регистрации), N Холма = {n['N']} (без B0, с Г-парами, (114)), N программы на момент регистрации = {n['программа']} (по положению в реестре); "
            f"code_sha {n['code_sha']}, params_sha {n['params_sha']} (из записи регистрации). Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено); все числа SBER — потолок. "
            f"Точные / простые: " + "; ".join(f"h{h}: {us[h]['exact']} / {us[h]['simple']}" for h in LD.HS) + f". HGT к HG по Холму (m = {n['N']}): p_holm = {hp:.3f}" + (" (не значимо)" if hp >= 0.05 else "")
            + (". Версия V2 — исправление по `VERIFY_C12` (Ж-324 п. 4, (131)); записанный `C12_DEV.md` оставлен как есть. Выпуск R11 — интегратор." if ver else ". FIX не выпускается: выпуск — интегратор после независимой проверки."), "", DEVIATIONS, ""]
    for h in LD.HS:
        body += md_h(h, us[h], res[h], n, ver)
    if ver:
        body += V2.dev_section(us[1], hp, n["N"])
        return {"C12_DEV_V2.md": "\n".join(body) + "\n"}
    cat = lambda f: pd.concat([f(h) for h in LD.HS])  # noqa: E731
    r1 = pd.concat([R10.r1_table(us[1], res[1], n["N"])])
    return {"C12_DEV.md": "\n".join(body) + "\n", "C12_R1.csv": r1.to_csv(index=False), "C12_SIMP.csv": cat(lambda h: simp_table(us[h])).to_csv(index=False), "C12_MECH.csv": cat(lambda h: mech_table(us[h])).to_csv(index=False),
            "C12_YEARS.csv": cat(lambda h: R9.years_table(us[h], ["B0", "F"])).to_csv(index=False), "C12_TICK.csv": cat(lambda h: R9.tick_table(us[h])).to_csv(index=False),
            "C12_SNAPS.csv": pd.concat([R10.snaps_table(us[1])]).to_csv(index=False)}


def main(argv: list) -> None:
    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in ("dev", "full", "v2")):
        raise SystemExit(__doc__)
    part, chk = (rest[0] if rest else None), flags[0] == "--check"
    out = {}
    if part in (None, "dev"):
        out.update(outputs())
    if part in (None, "full"):
        from models_v2.gl3v.t4c12 import repf12
        out.update(repf12.outputs(chk))
    if part in (None, "v2"):  # Р8-R11: версия V2 (исправление по VERIFY_C12) — новые файлы `C12_DEV_V2.md`, `C12_FULL_V2*`
        from models_v2.gl3v.t4c12 import repf12
        out.update(outputs(ver=True))
        out.update(repf12.outputs(chk, ver=True))
    bad = R9.sync(out, chk, DOC)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
