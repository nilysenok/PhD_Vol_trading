"""Р7-K11A, K11A-5: отчёт full `C11A_FULL.md` и таблицы `C11A_FULL*.csv` цикла 11А h1 (шкала О, 2017–2025, ключи FIX = снимок C8); вызывается из `rep11a.py`. По образцу `t4c10/repf10.py`.

Full — только принятое на dev: ряд читается из `T4C11AH1.F.full_h1.parquet` (`full11a calc`, пары `T4C11AH1.F.full` и `.C2k.full` зарегистрированы до счёта); не принято — F ≡ B0 (= HG цикла 10), новых расчётов нет, отчёт это говорит.
Рядом печатается часть 2022–2025 отдельной строкой (толкование (114): вне окна выбора, справочно, не выбор). Сравнение — `stat` без правки (импорт): точные версии HAR-J, XGBoost, LightGBM (`final_rows.base_frames`, (98)),
DM Ньюи–Уэста (HLN, одностороннее «F лучше»), бутстрап, Холм m = 9 (семейство H1). FIX читается только для самостоятельных моделей; выпуск и sha — в шапке. sha кода и карточек — из записи регистрации full-пары (№ 230 а).
Если FIX переиздан после записи, `--check` сверяет отчёт со своей же таблицей `C11A_FULL_STATS.csv` (классы № 178/215)."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.stat import core, final_rows as FR, final_stat as FS
from models_v2.gl3v.t4c11a import full11a as F11, rep11a
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import rep9 as R9, repf9 as RF

DOC = rep11a.DOC
MODELS, M_FAMILY, PART, COLS = RF.MODELS, RF.M_FAMILY, RF.PART, RF.COLS


def series_of(out=F11.T4):
    """(ключ, ряды ln, ступень, к2) принятой цепочки из файлов full; не принято — None."""
    try:
        f = F11.accepted(out)
    except F11.NotAccepted:
        return None
    df, meta = F11.read_series(out)
    if meta.get("id") != F11.pair_ids()[0] or meta.get("chain") != f:
        raise ValueError("чужая шапка файла full")
    key = df[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    return key, {"B0": df["lb0"].to_numpy(float), "HH": df["lhh"].to_numpy(float), "K": df["lk"].to_numpy(float), "F": df["lnf"].to_numpy(float)}, f, json.loads(F11.c2_path(out).read_text(encoding="utf-8"))


def stat_rows(sr) -> list:
    key, ser, _, _ = sr
    hy, rs = RF.frame(key, ser["F"]), []
    for m in MODELS:
        fr, bid = FR.base_frames(1, m, "full", "exact")
        r = FR.compare(dict(h=1, model=m, base=bid), lambda hy=hy: hy, lambda fr=fr: fr, 1, "full", keep_L=True)
        L = r.pop("_L", None)
        if L is not None:
            dm = core.dm_m17([], [], 1, L=L[L["year"].isin(PART)])
            r |= {"adv_part_pct": float(dm["rel_pct"]), "p1_part": float(dm["p1"])}
        rs.append(r)
    ix = [i for i, r in enumerate(rs) if "p1" in r]
    ph, pb = stats.holm(np.asarray([rs[i]["p1"] for i in ix], float), M_FAMILY), stats.holm(np.asarray([rs[i]["p_boot"] for i in ix], float), M_FAMILY)
    for i, a, b in zip(ix, ph, pb):
        rs[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": FS.status_of(float(a), rs[i]["p_boot"]), "adv_pct": 100 * (1 - rs[i]["m17_new"] / rs[i]["m17_base"])}
    return rs


def md_of(sts, t, sr, fsha: str, fix_rel: str) -> str:
    n = rep11a.n_cycle()
    head = ["# Гибрид (команда 4), цикл 11А, h = 1: итог на full, шкала О", ""]
    if sr is None:
        return "\n".join(head + [
            f"Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)). N dev цикла — {n['всего']} пар (N Холма {n['N']}, по строкам `T4C11A*`). "
            "Full-пары `T4C11AH1.F.full` и `.C2k.full` не регистрировались.", "",
            "## h = 1", "", "**Итог.** на dev ничего не принято → **F ≡ B0 (= HG цикла 10)**, full цикла 11А не считался (правило карточки: full — только принятого). "
            "Прежний итог — HG цикла 10 на full, `T4/C10/C10_FULL.md` (число не пересчитывалось здесь); кандидаты HGN и A3N на full не оценивались и не диагностировались.", ""]) + "\n"
    key, ser, f, c2 = sr
    m, s, mp = t["m17"], sts.set_index("model"), t["m17_part"]
    top = s["m17_base"].idxmin()
    r = s.loc[top]
    reg = next(x for x in reestr.read() if x["kind"] == "reg" and x["id"] == F11.pair_ids()[0])
    bits = [f"принят на dev F = {f} («{rep11a.PEEK}», (114))", f"М17 full шкалы О **{m['F']:.4f}** (цель {tabs.GOAL[1]:.3f} **{'достигнута' if m['F'] <= tabs.GOAL[1] else 'не достигнута'}**, {100 * (m['F'] / tabs.GOAL[1] - 1):+.2f} %)",
            f"B0 (HG цикла 10) {m['B0']:.4f} (F против B0 {100 * (m['F'] / m['B0'] - 1):+.2f} %, минус — F лучше); HH½ {m['HH']:.4f}; ядро K {m['K']:.4f}",
            f"часть 2022–2025 (справочно, не выбор): F {mp['F']:.4f}, B0 {mp['B0']:.4f}, HH½ {mp['HH']:.4f}, K {mp['K']:.4f}",
            f"сильнейшая самостоятельная (точная) — {top} {r['m17_base']:.4f}; F против неё {r['adv_pct']:+.2f} % (плюс — F лучше), p DM {r['p1']:.4f}, Холм (m = {M_FAMILY}) {r['p_holm']:.4f}, бутстрап {r['p_boot']:.4f}, статус «{r['status']}»",
            f"к2 full ({c2['n']} перестановок блоками по 22): p = {c2['p']:.3f} (не хуже F — {c2['n_le']} из {c2['n']}); к2 в решение не входит"]
    body = head + [f"Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (снимок C8, толкование (60)), 02.03.2026 и позже не читаются. Принято на dev: {f}. "
                   f"Цель гибрида засчитывается только при достижении на full с проверками (толкование (47)); числа SBER и панели — не подтверждение. Часть 2022–2025 печатается отдельной строкой по (114): окно просмотрено, справочно, не выбор. "
                   f"Сравнение — точные версии (98), Холм m = {M_FAMILY}; выпуск FIX: {fix_rel}. N dev цикла — {n['всего']} пар (N Холма {n['N']}); full-пары — по принятой (в N dev не входят); регистрация full {reg['time']}, "
                   f"code_sha {reg['code_sha'][:12]}, params_sha {reg['params_sha'][:12]} (из записи). FIX на момент записи: sha {fsha}. FIX не выпускается: выпуск — интегратор после независимой проверки.", "",
                   "## h = 1", "", "**Итог.** " + "; ".join(bits) + ".", "", f"Строк full {len(key)}, вход другого горизонта у {c2['n_in']}.", "",
                   "### 1.1 М17 full 2017–2025 (шкала О), без 2022 (диагностика), 2022–2025 (справочно, (114)), D1; против цели и B0", R9.md(t["main"].drop(columns=["h"]), 4), "",
                   f"### 1.2 F против точных самостоятельных моделей: DM (HLN, одностор.), Холм m = {M_FAMILY}, бутстрап, статус; adv_part_pct и p1_part — часть 2022–2025 справочно (без поправки)",
                   R9.md(sts.drop(columns=["h", "data", "note"]), 5), "", "### 1.3 По годам (М17 года)", R9.md(t["years"], 4), "", "### 1.4 По бумагам (QLIKE 2017–2025)", R9.md(t["tick"], 4), ""]
    return "\n".join(body) + "\n"


def _csv(t, sts) -> dict:
    if t is None:
        return {}
    return {"C11A_FULL.csv": t["main"].to_csv(index=False), "C11A_FULL_YEARS.csv": t["years"].to_csv(index=False), "C11A_FULL_TICK.csv": t["tick"].to_csv(index=False), "C11A_FULL_STATS.csv": sts.to_csv(index=False)}


def outputs(check: bool = False) -> dict:
    sr = series_of()
    if sr is None:
        return {"C11A_FULL.md": md_of(None, None, None, "", "")}
    t = RF.tables(sr[0], sr[1], 1)
    csv_p, md_p = DOC / "C11A_FULL_STATS.csv", DOC / "C11A_FULL.md"
    fsha, rel = RF.fix_sha(), f"R{json.loads((reestr.ROOT / 'docs/otchety/gl3v/FIX/FIX_h1.json').read_text(encoding='utf-8'))['release']} (текущий манифест `FIX_h*.json`)"
    if check and csv_p.exists() and md_p.exists():
        rec = next((ln.split("FIX на момент записи: sha ")[1].split(" ")[0].rstrip(".") for ln in md_p.read_text(encoding="utf-8").splitlines() if "FIX на момент записи" in ln), "")
        if rec and rec != fsha:                                                         # FIX переиздан после записи: статистика — из собственной таблицы отчёта
            sts = pd.read_csv(io.StringIO(csv_p.read_text(encoding="utf-8")))
            rel_old = next((ln.split("выпуск FIX: ")[1].split(". N dev")[0] for ln in md_p.read_text(encoding="utf-8").splitlines() if "выпуск FIX: " in ln), rel)
            return {"C11A_FULL.md": md_of(sts, t, sr, rec, rel_old)} | {k: v for k, v in _csv(t, sts).items() if k != "C11A_FULL_STATS.csv"}
    sts = RF.stat_table(stat_rows(sr))
    return {"C11A_FULL.md": md_of(sts, t, sr, fsha, rel)} | _csv(t, sts)
