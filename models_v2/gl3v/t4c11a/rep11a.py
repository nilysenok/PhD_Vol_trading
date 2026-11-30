"""Р7-K11A, K11A-4: отчёт `C11A_DEV.md` (счёт dev цикла 11А h1, шкала О) и таблицы `C11A_R1.csv`, `C11A_MECH.csv`, `C11A_YEARS.csv`, `C11A_TICK.csv`, `C11A_SNAPS.csv`, `C11A_C2.csv`; full — `repf11a.py` (`C11A_FULL*`).

  python3 -W ignore -m models_v2.gl3v.t4c11a.rep11a --write [dev|full]   пишет только новые файлы; файл есть с иным содержимым — отказ
  python3 -W ignore -m models_v2.gl3v.t4c11a.rep11a --check [dev|full]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ без записи. R1 (а)–(е) пересчитывается заново по рядам единицы (`stat10.r1_row` с контролями карточки `ladder11a.CTLS`), решение (`calc11a.decide`) сверяется с итогом бегуна; sha кода и карточек в шапке —
из ЗАПИСИ расчёта (реестр, строка регистрации), не из живого модуля (№ 230 а). Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок.
N Холма — число пар цикла без B0, G и C2k (11, по строкам `T4C11A*` своей регистрации, № 178/215); N программы — по положению последней регистрации цикла."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import stat10 as S
from models_v2.gl3v.t4c11a import calc11a as CA, io11a as IO, ladder11a as LD
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c9 import rep9 as R9

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C11/A"
GOAL = 0.300
BASE = "HG (гибрид h1 цикла 10, ряд единицы `T4C10H1`; вердикт Р7-VC10 «воспроизведено»)"
PEEK = "исследовательская, после просмотра dev-диагностики Р7-ARH-A (31 вариант видел dev до регистрации): первая цифра — потолок"
ROW_COLS = ["slot", "name", "base", "m17_base", "m17_alt", "adv_pct", "years_better", "year_worst_pct", "years_better_active", "tickers_better", "p_dm", "p_old", "p_holm_N", "se_pct", "mde_pct", "a", "b", "c", "d", "e42", "f_ctl", "pass", "reason"]
DEVIATIONS = ("↺ отступления (раскрыты до выводов): (1) блоки валидации R — `t4c7.walk.blocks_of` с эмбарго h (как C10), а не mini-R просмотра `e1_resid.blocks`: числа цикла могут отличаться от просмотра ARH11_A (точки R, HGN +1,00 % против +1,05 % просмотра к HG); "
              "(2) включение года — пул ≥ 200 дат (`walk10.MIN_DATES`, как C10 и карточка); (3) решение по C11А-1/2 сверено сборкой R1 из рядов файла; (4) к2 считается для обеих цепочек (HGN, A3N), хотя в решение не входит; "
              "результат реестра C2k — среднее D1 перестановок принятой цепочки, при F ≡ B0 — цепочки основного кандидата HGN; (5) автор кода и автор тестов листа — одна роль (задание листа); независимая проверка — V11A; "
              "(6) в командах шелла по ошибке стояли запрещённые формы: выполнены `python3 - <<EOF` ×3, `2>&1` ×1, `python3 -c` ×1 (только чтение и импорт модулей, ничего не писали, расчётов не делали); ещё heredoc ×1 и `sed -i` ×1 заблокированы хуком до выполнения; "
              "(7) строки таблицы механизма — Холм по своим строкам с m = max(N цикла, число строк таблицы) = 12 (в карточке «по своим строкам» без числа; при m = 11 Холм невозможен: строк 12) — решение класса B; "
              "(8) отчёт dev сгенерирован дважды: первая редакция имела неточную формулировку («вход другого горизонта»), файлы пересозданы генератором до проверки, числа не менялись.")


def n_cycle(path=reestr.REESTR) -> dict:
    """Пары dev `T4C11A*` и N программы на момент последней регистрации цикла (по положению строки; хвост реестра не влияет); N Холма — пары без B0, G и C2k."""
    rows = reestr.read(path)
    own = [i for i, r in enumerate(rows) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C11A")]
    if not own:
        raise ValueError("цикл 11А не зарегистрирован")
    upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    hyp = [r for r in rows if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C11A") and r["id"].split(".")[-1] not in LD.NOT_HYP]
    first = rows[own[0]]
    return {"всего": len(own), "N": len(hyp), "программа": len(upto) + reestr.n_prior(), "code_sha": first["code_sha"][:12], "params_sha": first["params_sha"][:12], "время": first["time"]}


def rows_again(u: dict) -> dict:
    """R1 заново по рядам единицы; решение правила (`decide`) обязано совпасть с итогом бегуна."""
    ser, out = u["series"], {}
    for nm, r0 in u["rows"].items():
        base, ctls = LD.CTLS[nm]
        r = S.r1_row({"key": u["key"], "h": 1}, ser, nm, base, ctls, True, r0["slot"])
        if r["pass"] != r0["pass"] or abs(r["m17_alt"] - r0["m17_alt"]) > 1e-15:
            raise RuntimeError(f"{nm}: пересчёт R1 ({r['pass']}) не совпал с бегуном ({r0['pass']})")
        out[nm] = r
    p = S.compare(u["key"], 1, ser["HGN"], ser["A3N"])["p_dm"]
    want = CA.decide(out, p) or "B0"
    if want != u["f_name"]:
        raise RuntimeError(f"решение по R1 ({want}) ≠ итог бегуна ({u['f_name']})")
    return out


def r1_table(u: dict, rows: dict, n: int) -> pd.DataFrame:
    ser = u["series"]
    ph = S.holm({nm: r["p_dm"] for nm, r in rows.items()}, n)
    out = []
    for nm, r in rows.items():
        c = S.compare(u["key"], 1, ser[r["base"]], ser[nm])
        out.append(dict(slot=r["slot"], name=nm, base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], years_better=r["years_better"], year_worst_pct=100 * r["year_worst"],
                        years_better_active=r["years_better_active"], tickers_better=r["tickers_better"], p_dm=r["p_dm"], p_old=r["p_old"], p_holm_N=ph[nm], se_pct=c["se_pct"], mde_pct=c["mde_pct"], a=r["a"], b=r["b"], c=r["c"],
                        d=r["d"], e42=r["e42"], f_ctl=r["f_ctl"], **{"pass": r["pass"]}, reason=r["reason"]))
    return pd.DataFrame(out).reindex(columns=ROW_COLS)


def mech_table(u: dict, n: int) -> pd.DataFrame:
    """Справочные сравнения и строки механизма; p_holm_N — Холм m = N по своим строкам (A3 к HH½, INL к LIN — для утверждения «поправка ядра с нулём на LIN дополняет гибрид»)."""
    ser = u["series"]
    out = [dict(alt=a, base=b, **S.compare(u["key"], 1, ser[b], ser[a])) for a, b in LD.MECH]
    ph = S.holm({f"{r['alt']}|{r['base']}": r["p_dm"] for r in out}, max(n, len(out)))      # m не меньше числа строк таблицы (12 справочных сравнений > N = 11)
    return pd.DataFrame([dict(alt=r["alt"], base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], p_dm=r["p_dm"], p_holm_N=ph[f"{r['alt']}|{r['base']}"], se_pct=r["se_pct"], mde_pct=r["mde_pct"], T=r["T"]) for r in out])


def snaps_table(u: dict) -> pd.DataFrame:
    out = []
    for nm, t in u["snaps"].items():
        for _, r in t.iterrows():
            out.append(dict(run=nm, year=int(r["year"]), active=bool(r["active"]), n_dates=int(r["n_dates"]), n_pairs=int(r["n_pairs"]), point=float(r["point"]), blocks_won=int(r["won"])))
    return pd.DataFrame(out, columns=["run", "year", "active", "n_dates", "n_pairs", "point", "blocks_won"])


def c2_table(u: dict, out_dir=IO.OUT) -> pd.DataFrame:
    rows = []
    for ch in LD.CHAINS:
        if IO.c2_path(ch, out_dir).exists():
            c = IO.read_c2(ch, out_dir)
            rows.append(dict(chain=ch, n=c["n"], p=c["p"], n_le=c["n_le"], m17_f=c["m17_f"], m17_perm_min=min(c["m17_perm"]), m17_perm_mean=float(np.mean(c["m17_perm"])), m17_perm_max=max(c["m17_perm"]), p_d1=c["p_d1"]))
    return pd.DataFrame(rows, columns=["chain", "n", "p", "n_le", "m17_f", "m17_perm_min", "m17_perm_mean", "m17_perm_max", "p_d1"])


def verdict(u: dict, rows: dict, c2: pd.DataFrame) -> str:
    m = {k: v["m17"] for k, v in u["scores"].items()}
    f = u["f_name"]
    if f == "B0":
        best = max(rows.values(), key=lambda r: r["adv"])
        txt = (f"ступень не принята: **F ≡ B0** ({BASE}), М17 dev {m['B0']:.4f}; строки лестницы справочные. Ближайшая ступень {best['name']}: {100 * best['adv']:+.2f} % к базе, не прошла: {best['reason']}. "
               f"Объявлено до счёта (карточка, разд. 4): при B0 = HG вероятен исход F ≡ HG, мощность против HG недостаточна.")
    else:
        txt = f"**принят F = {f}** (R1 (а)–(е) против B0); М17 dev {m[f]:.4f} против B0 {m['B0']:.4f} ({100 * (1 - m[f] / m['B0']):+.2f} %). **Пометка: {PEEK}.**"
    k2 = "к2 не считался." if not len(c2) else "к2 (19 перестановок блоками по 22; в решение не входит): " + "; ".join(
        f"{r.chain} p = {r.p:.3f} (не хуже ступени {r.n_le} из {r.n})" + ("; **p ≥ 0,10: при строгом чтении контроль к2 не пройден**" if r.p >= 0.10 - 1e-12 else "") for r in c2.itertuples())
    return f"**Итог.** {txt} {k2} к1 (`C1k`) М17 dev {m['C1k']:.4f}. Ориентир цели {GOAL:.3f} — решение только по full."


def md_dev(u: dict, rows: dict, n: dict, c2: pd.DataFrame, mech: pd.DataFrame) -> list:
    sers = ["B0", "HH", "F", *u["rows"]]
    ch = [f"- {nm}: точки R по годам {[(int(r.year), r.point if r.active else None) for r in u['snaps'][nm].itertuples()]}" for nm in ("HGN", "A3N", "INL")]
    out = [f"## h = 1", "", verdict(u, rows, c2), "", f"Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31, строк входа ядра {u['n_in']} (все в кадре). Пар dev в реестре: {len(LD.registered())}.", "",
           f"### 1.1 База B0 = {BASE}; М17 dev рядов цикла", R9.md(pd.DataFrame([{"ряд": k, "М17": v["m17"], "D1": v["d1"]} for k, v in u["scores"].items()]), 4), "",
           f"### 1.2 R1 (а)–(е), p = 0,10 (DM по STAT_CARD): adv — преимущество к базе; (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) М17 ≤ базы, (е) по точке лучше контролей; "
           f"p_holm_N — Холм m = {n['N']} (справочно); se_pct, mde_pct — SE разности и MDE = 2,123·SE в % от М17 базы (мощность)", R9.md(r1_table(u, rows, n["N"]), 4), "", R9.ctl_lines(rows), "",
           f"A3N против HGN (правило разд. 5 п. 2): p DM {u['dm_a3n_hgn']['p_dm']:.3f}, преимущество {100 * u['dm_a3n_hgn']['adv']:+.2f} %.", "",
           f"### 1.3 Механизм и справочные сравнения (печатаются всегда, в решение не входят): alt против base, p DM, Холм по своим строкам (m = {max(n['N'], len(mech))}: N цикла, но не меньше числа строк — решение класса B), SE и MDE", R9.md(mech, 4), "",
           f"Утверждение «поправка ядра с нулём на LIN дополняет гибрид» (A3 к HH½): " + ("ставится" if float(mech[(mech['alt'] == 'A3') & (mech['base'] == 'HH')]['p_holm_N'].iloc[0]) < 0.10 else "не ставится") + " (критерий — p Холма < 0,10, карточка разд. 5 п. 4).", "",
           "### 1.4 По годам (М17 года, dev)", R9.md(R9.years_table({**u, "h": 1}, sers).drop(columns=["h"]), 4), "", "### 1.5 По бумагам (QLIKE dev): B0, F, разность %", R9.md(R9.tick_table({**u, "h": 1}).drop(columns=["h"]), 4), "",
           "### 1.6 Процедура R по годам (пул ≥ 200 дат; точка — число деревьев или λ, 0 — g ≡ 0; blocks_won — выигранных блоков из 3)", *ch, "", R9.md(snaps_table(u), 3), ""]
    if len(c2):
        out += ["### 1.7 к2: 19 блочных перестановок входов корректора", R9.md(c2, 4), ""]
    return out


def outputs(out_dir=IO.OUT) -> dict:
    u = IO.load_unit(out_dir)
    rows = rows_again(u)
    n, c2 = n_cycle(), c2_table(u, out_dir)
    mech = mech_table(u, n["N"])
    pmin = float(r1_table(u, rows, n["N"])["p_holm_N"].min())
    body = ["# Гибрид (команда 4), цикл 11А, h = 1: внутренняя архитектура (нормированный корректор деревьев над гибридом HGN; двухуровневая архитектура A3N), счёт dev на шкале О", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние ((70)), DM — одна методика STAT_CARD; карточка `C11_CARD_h1.md`; пары зарегистрированы до счёта "
            f"({n['время']}): {n['всего']}, N Холма = {n['N']} (без B0, G и C2k), N программы на момент регистрации = {n['программа']} (по положению в реестре); code_sha {n['code_sha']}, params_sha {n['params_sha']} (из записи регистрации). "
            f"Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено); все числа SBER — потолок. Принято на dev: {u['f_name'] if u['f_name'] != 'B0' else 'ничего'}. Статус чисел — {PEEK}. "
            f"По Холму m = {n['N']} наименьший p_holm_N среди ступеней цикла — {pmin:.3f}" + (" (ни одна ступень не значима по Холму)" if pmin >= 0.05 else "")
            + ". FIX не выпускается: выпуск — интегратор после независимой проверки (V11A).", "", DEVIATIONS, ""]
    body += md_dev(u, rows, n, c2, mech)
    return {"C11A_DEV.md": "\n".join(body) + "\n", "C11A_R1.csv": r1_table(u, rows, n["N"]).to_csv(index=False), "C11A_MECH.csv": mech.to_csv(index=False),
            "C11A_YEARS.csv": R9.years_table({**u, "h": 1}, ["B0", "HH", "F"]).to_csv(index=False), "C11A_TICK.csv": R9.tick_table({**u, "h": 1}).to_csv(index=False), "C11A_SNAPS.csv": snaps_table(u).to_csv(index=False),
            "C11A_C2.csv": c2.to_csv(index=False)}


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
        from models_v2.gl3v.t4c11a import repf11a
        out.update(repf11a.outputs(chk))
    bad = R9.sync(out, chk, DOC)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
