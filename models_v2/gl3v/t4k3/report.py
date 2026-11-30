"""K3-0: отчёт `K3_CMP.md` + таблица `K3_CMP.csv` из рядов (генератор; числа — только из рядов, ключа регистрации `K3_RUN.json` и мета зёрен).

python3 -W ignore -m models_v2.gl3v.t4k3.report --write | --check | --record
--write: готовый файл не перезаписывается (отказ, файл не меняется, M13). --check: ТОЛЬКО чтение (sha выходов до и после равны, M9), rc 1 при расхождении.
--record: результаты в реестр (`reestr.record`, M17 full рядов MON и HS22′), один раз. Неизвестный флаг — rc 2 без записи.
sha кода рядов и входов — из ключа регистрации и мета зёрен (не из живого кода); sha кода сравнения (замыкание cmp, report) — живое, расхождение — красный.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k3 import cmp as C, frame, mon_full, reg as R

MD, CSV = R.DOC / "K3_CMP.md", R.DOC / "K3_CMP.csv"
DIAG_TXT = R.DIAG / "out/k3_cmp.txt"
BANNED = (r"отложенн", r"независим", r"заменить\b", r"замените\b")
DIAG_WIN = {"dev (t⁺ ≤ 2021)": "dev (t⁺ ≤ 2021)", "стресс 2020-02…04 по d (историческая стресс-проверка, изученный период)": "стресс 2020-02…04 по d (изученный период)",
            "стресс 2020-02…04 по t⁺ (историческая стресс-проверка, изученный период)": "стресс 2020: t⁺ в 2020-02…04 (изученный период)", "dev без d в 2020-02…04": "dev без d в 2020-02…04"}
EXPECT = ("ожидание до счёта (карточка, разд. 2.2, оценка порядка): H-K3.1 MON к F3 +5…+20 % при MDE ≈ 19–31 % (мощность ≈ 0,3–0,6); "
          "H-K3.2 HS22′ к HS22 +3…+12 % при MDE ≈ 14 % (мощность ≈ 0,2–0,5)")


def scan_words(text: str) -> list:
    """Запрещённые слова отчёта K3 (без учёта регистра, № 187)."""
    return [m.group(0) for p in BANNED for m in re.finditer(p, text, flags=re.I)]


def f(v, nd=4) -> str:
    return "—" if v == "" or v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):.{nd}f}"


def sgn(v) -> str:
    return "—" if v == "" or (isinstance(v, float) and np.isnan(v)) else f"{float(v):+.2f}"


def rows_table(t: pd.DataFrame) -> list:
    out = ["| пара (база → ряд) | строк / дат | М17 база | М17 ряд | Δ % | p DM | SE % | MDE % | бумаг лучше | годы по d (Δ %) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        if r.status == "нет ряда в окне":
            out.append(f"| {r.title} | — | — | — | — | — | — | — | — | нет ряда в окне |")
            continue
        out.append(f"| {r.title} | {int(r.n_rows)} / {int(r.n_dates)} | {f(r.m17_base)} | {f(r.m17_alt)} | {sgn(r.adv_pct)} | {f(r.p_dm)} | {f(r.se_pct, 2)} | {f(r.mde_pct, 2)} | "
                   f"{int(r.tickers)}/17 | {r.years_tp if r.hyp else r.years_d}{'' if r.status == 'ok' else ' (' + r.status + ')'}{' (годы по t⁺)' if r.hyp else ''} |")
    return out


def render(tab: pd.DataFrame, run: dict, meta: dict) -> str:
    h = tab[tab["hyp"] != ""].set_index("hyp")
    L = ["# K3_CMP — исследовательское сравнение MON и HS22′ (h22): full, 2022–2025, стресс-проверка 2020", "",
         f"**{R.SIGN}**", "",
         "Статус: исследовательский результат («потолок / просмотр», (71)); выбор — только по dev (70). Окно 2022–2025 просмотрено для других моделей; ряды MON и HS22′ на нём считаются впервые. "
         "Шок 2020 — историческая стресс-проверка (изученный период). Данные ≥ 2026-03-02, `test_locked/`, `.env` не читались (сторож дат).", "",
         f"Регистрация {run['time']}; N программы на дату регистрации {run['n_program']}, строк K3-0 {run['n_own']} (из ключа `K3_RUN.json`, не из живого реестра). "
         f"sha кода рядов (из записи) `{run['code_sha'][:12]}`; sha кода зёрен MON (мета) `{meta['code_sha'][:12]}`; sha карточки `{run['card_sha'][:12]}`; "
         f"sha кода сравнения `{R.code_sha(('cmp', 'report'))[:12]}`; зёрна MON {', '.join(map(str, R.SEEDS))}, строк в зерне {meta['n_rows']}, max дата {meta['max_date']}.", "",
         "## 1. Предрегистрированные гипотезы (окно 2022–2025, t⁺ ≥ 2022-01-01, 18 391 строка)", "",
         f"{R.HYP_TXT}. DM — STAT_CARD, α = {R.ALPHA}; Δ % — плюс: ряд лучше базы; бутстрап — блочный по датам (блок 22, B = 2000), пул строк, 90 %-интервал Δ.", "", EXPECT + ".", ""]
    for hid in ("H-K3.1", "H-K3.2"):
        r = h.loc[hid]
        v = C.verdict(float(r.adv_pct), float(r.p_holm_m2))
        L += [f"### {hid}: {R.HYP[hid]}", "",
              f"- {r.title}: М17 {f(r.m17_alt)} против {f(r.m17_base)}; Δ {sgn(r.adv_pct)} %; p DM {f(r.p_dm)}; **p Холма (m = {R.M_FAMILY}) {f(r.p_holm_m2)}**; p Холма (m = N = {run['n_program']}) {f(r.p_holm_N)}; "
              f"SE {f(r.se_pct, 2)} %, MDE {f(r.mde_pct, 2)} %; бутстрап 90 % Δ [{sgn(r.boot_lo90)}; {sgn(r.boot_hi90)}] %; бумаг лучше {int(r.tickers)}/17; годы по t⁺ (Δ %): {r.years_tp}.",
              f"- Исход ({R.HYP[hid]}; Δ > 0 и p Холма m = {R.M_FAMILY} < {R.ALPHA}): **{v}**. Предрегистрированная исследовательская проверка; окно 2022–2025 просмотрено для других моделей; на выпуск и базу не влияет.", ""]
    L += ["## 2. Таблицы сравнения по окнам", "",
          "Δ % — плюс: «ряд» лучше «базы». DM — STAT_CARD, печатается при T ≥ 44 дат (иначе «—»: не тест); в окнах стресса 62 даты — это около 2 непересекающихся блоков при лаге 29, p справочный. "
          "F3L, HS22L (контроль «тот же уровень») есть только на dev (Г-пара `T4K3H22.G`, посчитана архитектором до регистрации — просмотр).", ""]
    for wn in tab["window"].drop_duplicates():
        t = tab[tab["window"] == wn]
        L += [f"### Окно: {wn}", ""] + rows_table(t) + [""]
    L += ["## 3. Раскрытие", "",
          "- Dev-часть MON full побитно равна `T3c11.M22.h22.s42/43/44` (сверка перед записью каждого зерна); при MON := F3 HS22′ ≡ HS22 (сверка до записи).",
          "- Числа dev-ячеек совпадают с диагностикой архитектора `diag/out/k3_cmp.txt` (M17 — до 5·10⁻⁵ при четырёх печатных знаках диагностики и до 1·10⁻⁵ по пятизначным строкам; Δ — до 0,006 п. п.); "
          "p DM совпадает с диагностикой до 6·10⁻⁵ (четыре печатных знака).",
          "- Решения по full не принимаются; строки сравнения не меняют роль выпуска и базу.", ""]
    return "\n".join(L)


def load_all(out: Path = R.T4) -> tuple:
    run = R.Reg().load()
    key = frame.load_key()
    h = frame.build(key, mon_full.mon_ln(out))
    tab = C.build_table(h, run["n_program"])
    meta = json.loads(R.mon_meta(R.SEEDS[0], out).read_text(encoding="utf-8"))
    return run, h, tab, meta


def csv_text(tab: pd.DataFrame) -> str:
    return tab.to_csv(index=False)


def write_files(tab: pd.DataFrame, run: dict, meta: dict, md: Path = MD, csv: Path = CSV) -> None:
    """Отказы — до любой записи: готовый файл (M13), запрещённые слова (M11). Запись: таблица, затем отчёт."""
    exist = [str(p) for p in (md, csv) if p.exists()]
    if exist:
        raise R.Refusal(f"отчёт уже записан, перезапись отказана: {exist}")
    txt = render(tab, run, meta)
    bad = scan_words(txt)
    if bad:
        raise R.Refusal(f"запрещённые слова в отчёте: {bad}")
    csv.write_text(csv_text(tab), encoding="utf-8")
    md.write_text(txt, encoding="utf-8")


def write() -> None:
    R.Reg().registered(R.MON)
    run, _, tab, meta = load_all()
    write_files(tab, run, meta)


def compare_outputs(tab: pd.DataFrame, run: dict, meta: dict, md: Path = MD, csv: Path = CSV) -> list:
    """Только чтение: файлы отчёта против пересчёта из рядов (число, знак, слово) и сканер слов."""
    bad = []
    if csv_text(tab) != csv.read_text(encoding="utf-8"):
        bad.append("K3_CMP.csv ≠ пересчёту из рядов")
    if render(tab, run, meta) != md.read_text(encoding="utf-8"):
        bad.append("K3_CMP.md ≠ генератору (число, знак или слово подменены)")
    return bad + [f"запрещённое слово: {w}" for w in scan_words(md.read_text(encoding="utf-8"))]


def diag_cells(path: Path = DIAG_TXT) -> dict:
    """{(окно диагностики, заголовок пары): (М17 ряд, М17 база, Δ %)} и пятизначные М17 dev рядов из диагностики."""
    cells, win, five = {}, None, {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## окно: (.+?); строк", ln)
        if m:
            win = m.group(1)
        m = re.match(r"- (.+?): М17 ([\d.]+) против ([\d.]+); Δ ([+-][\d.]+) %; DM p ([\d.]+)", ln)
        if m and win:
            cells[(win, m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
        m = re.match(r"М17 dev (\S+)\s+([\d.]+)", ln)
        if m:
            five[m.group(1)] = float(m.group(2))
    return {"cells": cells, "five": five}


def check_diag(tab: pd.DataFrame, dg: dict) -> list:
    bad = []
    for r in tab.itertuples():
        w = DIAG_WIN.get(r.window)
        if w is None or r.status == "нет ряда в окне":
            continue
        c = dg["cells"].get((w, r.title))
        if c is None:
            bad.append(f"диагностика: нет ячейки {w} / {r.title}")
        elif abs(c[0] - r.m17_alt) > 5e-5 or abs(c[1] - r.m17_base) > 5e-5 or abs(c[2] - r.adv_pct) > 0.006 or abs(c[3] - r.p_dm) > 6e-5:
            bad.append(f"ячейка {w} / {r.title}: {r.m17_alt:.5f} {r.m17_base:.5f} {r.adv_pct:.3f} против диагностики {c}")
    dev = tab[(tab["window"] == "dev (t⁺ ≤ 2021)")].set_index(["base", "alt"])
    for nm, (b, a, col) in {"MON": ("F3", "MON", "m17_alt"), "F3": ("F3", "MON", "m17_base"), "HS22": ("HS22", "HS22p", "m17_base"), "HS22p": ("HS22", "HS22p", "m17_alt")}.items():
        if abs(float(dev.loc[(b, a), col]) - dg["five"][nm]) > 1e-5:
            bad.append(f"М17 dev {nm}: {float(dev.loc[(b, a), col]):.5f} против {dg['five'][nm]}")
    return bad


def check() -> list:
    """Только чтение. Список расхождений (пуст — красного нет)."""
    bad = R.Reg().check()
    if bad:
        return bad
    run, h, tab, meta = load_all()
    for s in R.SEEDS:
        m = json.loads(R.mon_meta(s).read_text(encoding="utf-8"))
        if m["code_sha"] != run["code_sha"] or m["dev_rows_bitwise"] != R.N_ROWS["dev"] or m["registered"] != run["time"]:
            bad.append(f"зерно {s}: sha кода, число сверенных dev-строк или время регистрации не совпали с записью")
    if len(h) != R.N_ROWS["full"] or int(h["dev"].sum()) != R.N_ROWS["dev"] or int((h["tp"] >= "2022-01-01").sum()) != R.N_ROWS["w2022"]:
        bad.append(f"числа строк: {len(h)} / {int(h['dev'].sum())} / {int((h['tp'] >= '2022-01-01').sum())} ≠ {tuple(R.N_ROWS.values())}")
    for p, (col, ref) in ((R.hsp_file(), ("lnf", h["HS22p"])), ):
        d = R.read_guarded(p).sort_values(["date", "ticker"]).reset_index(drop=True)
        if not np.array_equal(d[col].to_numpy(), ref.to_numpy()):
            bad.append(f"{p.name} ≠ пересчёту из каналов")
    g = R.read_guarded(R.g_file()).sort_values(["date", "ticker"]).reset_index(drop=True)
    dv = h[h["dev"]].reset_index(drop=True)
    if not all(np.array_equal(g[c].to_numpy(), dv[c].to_numpy()) for c in ("mbar", "F3L", "HS22L")):
        bad.append(f"{R.g_file().name} ≠ пересчёту")
    bad += compare_outputs(tab, run, meta)
    bad += check_diag(tab, diag_cells())
    return bad


def record() -> None:
    t = pd.read_csv(CSV)
    full = t[t["window"] == "full 2017–2025 (просмотр)"].set_index(["base", "alt"])
    for i, key in ((R.MON, ("F3", "MON")), (R.HSP, ("HS22", "HS22p"))):
        reestr.record(i, float(full.loc[key, "m17_alt"]), h=R.H)


def main(a: list) -> int:
    if a == ["--write"]:
        write()
        print("записано:", MD.name, CSV.name)
        return 0
    if a == ["--check"]:
        bad = check()
        print("K3_CMP --check:", "ок" if not bad else bad)
        return 1 if bad else 0
    if a == ["--record"]:
        record()
        print("результаты записаны в реестр (М17 full)")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
