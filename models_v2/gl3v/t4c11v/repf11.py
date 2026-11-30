"""Р7-K11V, K11V1-6: отчёт full `C11V1_FULL.md` и таблицы `C11V1_FULL*.csv` угла В1 h22 (шкала О, 2017–2025, ключи FIX = снимок C8); вызывается из `rep11.py`. По образцу `t4c10/repf10.py`.

Full — только принятое на dev: ряд читается из `T4C11V1H22.F.full_h22.parquet` (`full11 calc`, пары `T4C11V1H22.F.full` и `.C2k.full` зарегистрированы до счёта); непринятое — F ≡ B0 = HS22, новых расчётов нет, full ступеней S1/S2 не считался и не просматривался.
Для справки при непринятом печатается только М17 full базы HS22 (ряд цикла 9, PIN) и остаток до цели — не оценка ступеней. Рядом при принятом — часть 2022–2025 отдельной строкой (толкование (114): вне окна выбора, справочно, не выбор).
Сравнение — `stat` без правки (импорт): точные версии HAR-J, XGBoost, LightGBM (`final_rows.base_frames`, (59), (98)) из манифестов FIX (выпуск R8, коммит 6311809e), DM Ньюи–Уэста (HLN, одностороннее «F лучше»), бутстрап, Холм m = 9 (3 h × 3 модели, семейство H1);
sha манифестов — в шапке. sha кода и карточек — из записи регистрации full-пары (не из живого модуля, № 230 а). Если FIX переиздан после записи, `--check` сверяет отчёт со своей же таблицей `C11V1_FULL_STATS.csv` (классы № 178/215)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.stat import core, final_rows as FR, final_stat as FS
from models_v2.gl3v.t4c11v import full11 as F11, kadr11 as K, rep11
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import repf9 as RF, rep9 as R9

DOC = rep11.DOC
MODELS, M_FAMILY, PART = RF.MODELS, RF.M_FAMILY, RF.PART
COLS = RF.COLS


def series_of(out=F11.T4):
    """(ключ, ряды ln, ступень, к2) принятого из файлов full; не принято — None."""
    try:
        f = F11.accepted(out)
    except F11.NotAccepted:
        return None
    df, meta = F11.read_series(out)
    if meta.get("id") != F11.pair_ids()[0] or meta.get("chain") != f:
        raise ValueError("чужая шапка файла full")
    key = df[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    return key, {"B0": df["lb0"].to_numpy(float), "F": df["lnf"].to_numpy(float)}, f, F11.read_c2(out)


def stat_rows(sr) -> list:
    rs = []
    if sr is None:
        return rs
    key, ser, _, _ = sr
    hy = RF.frame(key, ser["F"])
    for m in MODELS:
        fr, bid = FR.base_frames(22, m, "full", "exact")
        r = FR.compare(dict(h=22, model=m, base=bid), lambda hy=hy: hy, lambda fr=fr: fr, 22, "full", keep_L=True)
        L = r.pop("_L", None)
        if L is not None:
            dm = core.dm_m17([], [], 22, L=L[L["year"].isin(PART)])
            r |= {"adv_part_pct": float(dm["rel_pct"]), "p1_part": float(dm["p1"])}
        rs.append(r)
    ix = [i for i, r in enumerate(rs) if "p1" in r]
    ph, pb = stats.holm(np.asarray([rs[i]["p1"] for i in ix], float), M_FAMILY), stats.holm(np.asarray([rs[i]["p_boot"] for i in ix], float), M_FAMILY)
    for i, a, b in zip(ix, ph, pb):
        rs[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": FS.status_of(float(a), rs[i]["p_boot"]), "adv_pct": 100 * (1 - rs[i]["m17_new"] / rs[i]["m17_base"])}
    return rs


def md_h(sr, st: pd.DataFrame, t) -> list:
    if sr is None:
        fr = K.frame("full")
        m = K.m17_of(fr, fr["b0"])
        return ["## h = 22 (угол В1)", "", "**Итог.** на dev ничего не принято → **F ≡ B0 = HS22** (резерв цикла 9; ряд единицы C8/C9 с PIN); full ступеней S1 (ASY½) и S2 (TS0-DN) не считался и не просматривался (70), (71); "
                f"в таблицы достижения целей строка не входит. Справка по базе: М17 full HS22 (ряд цикла 9, шкала О) **{m:.4f}**, цель {rep11.GOAL:.3f}: остаток {100 * (m / rep11.GOAL - 1):+.2f} % "
                f"({'достигнута' if m <= rep11.GOAL else 'не достигнута'}); строк full {len(fr['key'])}, у {len(fr['key']) - fr['n_in']} из них нет P5½ (HS22 ≡ M22).", ""]
    key, ser, f, c2 = sr
    m, s, mp = t["m17"], st[st["h"] == 22].set_index("model"), t["m17_part"]
    top = s["m17_base"].idxmin()
    r = s.loc[top]
    bits = [f"принят на dev F = {f} («{rep11.PEEK}», (114))", f"М17 full шкалы О **{m['F']:.4f}** (цель {rep11.GOAL:.3f} **{'достигнута' if m['F'] <= rep11.GOAL else 'не достигнута'}**, "
            f"{100 * (m['F'] / rep11.GOAL - 1):+.2f} %)", f"B0 (HS22) {m['B0']:.4f} (F против B0 {100 * (m['F'] / m['B0'] - 1):+.2f} %, минус — F лучше)",
            f"часть 2022–2025 (справочно, не выбор): F {mp['F']:.4f}, B0 {mp['B0']:.4f}",
            f"сильнейшая самостоятельная (точная) — {top} {r['m17_base']:.4f}; F против неё {r['adv_pct']:+.2f} % (плюс — F лучше), p DM {r['p1']:.4f}, Холм (m = {M_FAMILY}) {r['p_holm']:.4f}, "
            f"бутстрап {r['p_boot']:.4f}, статус «{r['status']}»",
            f"к2 full ({c2['n']} перестановок блоками по 22): p = {c2['p']:.3f} (не хуже F — {c2['n_le']} из {c2['n']}); к2 в решение не входит. C1k full не считался (❓)"]
    return ["## h = 22 (угол В1)", "", "**Итог.** " + "; ".join(bits) + ".", "", f"Строк full {len(key)}, вход P5½ у {c2['n_in']}; у остальных F ≡ HS22.", "",
            "### 22.1 М17 full 2017–2025 (шкала О), без 2022 (диагностика), 2022–2025 (справочно, (114)), D1; против цели и B0", R9.md(t["main"].drop(columns=["h"]), 4), "",
            f"### 22.2 F против точных самостоятельных моделей: DM (HLN, одностор.), Холм m = {M_FAMILY}, бутстрап, статус; adv_part_pct и p1_part — часть 2022–2025 справочно (без поправки)",
            R9.md(st.drop(columns=["h", "data", "note"]), 5), "", "### 22.3 По годам (М17 года)", R9.md(t["years"], 4), "", "### 22.4 По бумагам (QLIKE 2017–2025)", R9.md(t["tick"], 4), ""]


def md_of(sts: pd.DataFrame, tl, sr, fsha: str, rel: str) -> str:
    n = rep11.n_cycle()
    acc = sr[2] if sr is not None else "ничего"
    reg = next((r for r in reestr.read() if r["kind"] == "reg" and r["id"] == F11.pair_ids()[0]), None)
    regs = f"регистрация full {reg['time']}, code_sha {reg['code_sha'][:12]}, params_sha {reg['params_sha'][:12]} (из записи)" if reg else "full-пары не регистрировались (не принято на dev)"
    body = ["# Гибрид (команда 4), цикл 11, угол В1, h = 22: итог на full, шкала О", "",
            f"Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (снимок C8, толкование (60)), 02.03.2026 и позже не читаются. Принято на dev: {acc}. "
            f"Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками (толкование (47)); числа SBER и панели — не подтверждение. Часть 2022–2025 печатается отдельной строкой по (114): окно просмотрено, справочно, не выбор. "
            f"Сравнение — точные версии (59), (98), Холм m = {M_FAMILY}. N dev В1 — {n['всего']} пар (N Холма {n['N']}, по строкам `T4C11V1H22.*`); full-пары — по принятым (в N dev не входят); {regs}. "
            f"FIX на момент записи: выпуск {rel}, sha {fsha}. FIX не выпускается: выпуск — интегратор после независимой проверки.", ""]
    return "\n".join(body + md_h(sr, sts, tl)) + "\n"


def _csv(tl, sts: pd.DataFrame) -> dict:
    if tl is None:
        return {}
    return {"C11V1_FULL.csv": tl["main"].to_csv(index=False), "C11V1_FULL_YEARS.csv": tl["years"].to_csv(index=False), "C11V1_FULL_TICK.csv": tl["tick"].to_csv(index=False), "C11V1_FULL_STATS.csv": sts.to_csv(index=False)}


def release() -> str:
    import json
    return f"R{json.loads((RF.S.FIX / 'FIX_h22.json').read_text(encoding='utf-8'))['release']}"


def outputs(check: bool = False) -> dict:
    sr = series_of()
    tl = RF.tables(sr[0], sr[1], 22) if sr is not None else None
    csv_p, md_p = DOC / "C11V1_FULL_STATS.csv", DOC / "C11V1_FULL.md"
    fsha, rel = RF.fix_sha(), release()
    if check and sr is not None and csv_p.exists() and md_p.exists():
        rec = next((ln.split("sha ")[1].split(" ")[0].rstrip(".") for ln in md_p.read_text(encoding="utf-8").splitlines() if "FIX на момент записи" in ln), "")
        if rec and rec != fsha:                                                         # FIX переиздан после записи: статистика — из собственной таблицы отчёта
            sts, fsha = pd.read_csv(io.StringIO(csv_p.read_text(encoding="utf-8"))), rec
            rel = next((ln.split("выпуск ")[1].split(",")[0] for ln in md_p.read_text(encoding="utf-8").splitlines() if "FIX на момент записи" in ln), rel)
            return {"C11V1_FULL.md": md_of(sts, tl, sr, fsha, rel)} | {n: v for n, v in _csv(tl, sts).items() if n != "C11V1_FULL_STATS.csv"}
    sts = RF.stat_table(stat_rows(sr)) if sr is not None else pd.DataFrame(columns=COLS)
    return {"C11V1_FULL.md": md_of(sts, tl, sr, fsha, rel)} | _csv(tl, sts)
