"""Р7-C12, K12-6: отчёт full `C12_FULL.md` и таблицы `C12_FULL*.csv` цикла 12 (шкала О, 2017–2025, ключи FIX = снимок C8); вызывается из `rep12.py`. По образцу `t4c10/repf10.py`.

Full — только принятое на dev: ряды читаются из `T4C12H<h>.<имя>.full_h<h>.parquet` (`full12 calc`, пары зарегистрированы до счёта). Рядом всегда печатается часть 2022–2025 отдельной строкой (толкование (114): вне окна выбора, справочно, не выбор).
Сравнение — `stat` без правки (импорт): DM Ньюи–Уэста (HLN, одностороннее «наша лучше»), бутстрап, с точными и с рекомендованными версиями самостоятельных моделей HAR-J, XGBoost, LightGBM ((98); роли — из манифестов FIX выпуска,
записанного в шапке, (126)). Холм: семейство m = 9 (3 h × 3 модели) отдельно для каждой пары «наша версия (точная / простая) × роль базы (точная / рекомендованная)» — ↺ расширение семейств цикла 9–10 (там только «точная база»).
Точная h5 = F5c цикла 9 (ряд `T4C9H5.F.full_h5`), простая h5 = F5s. `--check` берёт выпуск FIX из шапки файла и пересчитывает статистику из рядов под архивом этого выпуска (`repfix9`, классы № 178/215/222)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.stat import core, final_rows as FR, final_stat as FS, series as S
from models_v2.gl3v.t4c12 import full12 as F12, ladder12 as LD, rep12, repf12v2 as V2, reg12 as RG
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import repf9 as RF, repfix9 as FX, rep9 as R9

DOC = rep12.DOC
MODELS, M_FAMILY, PART = RF.MODELS, RF.M_FAMILY, RF.PART
ROLES = (("exact", "точная"), ("rec", "рекомендованная"))
COLS = ["h", "ours", "kind", "role", "model", "base", "m17_hyb", "m17_base", "adv_pct", "T", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "ci_lo", "ci_hi", "status", "adv_part_pct", "p1_part", "data", "note"]


def labels(h: int, names: tuple) -> dict:
    """{подпись в таблицах: (вид, ряд)}: точная и простая версия цикла (h1 — одна)."""
    if h == 1:
        return {"HGT": ("точная = простая", "F")}
    if h == 5:
        return {"F5c (B0)": ("точная", "B0"), "F5s": ("простая", "F5s")}
    return {"HS22s": ("точная", "HS22s"), **({"HS22ss": ("простая", "HS22ss")} if "HS22ss" in names else {})}


def series_of(h: int, out=F12.T4):
    """(ключ, ряды ln, имена, к2) принятого h из файлов full; не принято — None."""
    try:
        names = F12.accepted(h, out)
    except F12.NotAccepted:
        return None
    dfs, key = {}, None
    for n in names:
        df, meta = F12.read_series(h, n, out)
        if meta.get("id") != f"T4C12H{h}.{n}.full":
            raise ValueError(f"h{h}: чужая шапка файла full ({n})")
        k = df[["date", "ticker", "y", "tp"]].reset_index(drop=True)
        if key is not None and not k.equals(key):
            raise ValueError(f"h{h}: ключи рядов {names} различаются")
        key, dfs[n] = k, df
    ser = {"B0": dfs[names[0]]["lb0"].to_numpy(float)} | {("F" if n == "F" else n): dfs[n]["lnf"].to_numpy(float) for n in names}
    return key, ser, names, (F12.read_c2(out) if h == 1 else None)


def stat_rows() -> list:
    rs = []
    for h in LD.HS:
        sr = series_of(h)
        if sr is None:
            continue
        key, ser, names, _ = sr
        for lab, (kind, sk) in labels(h, names).items():
            hy = RF.frame(key, ser[sk])
            for which, rname in ROLES:
                for m in MODELS:
                    fr, bid = FR.base_frames(h, m, "full", which)
                    r = FR.compare(dict(h=h, ours=lab, kind=kind, role=rname, model=m, base=bid), lambda hy=hy: hy, lambda fr=fr: fr, h, "full", keep_L=True)
                    L = r.pop("_L", None)
                    if L is not None:
                        dm = core.dm_m17([], [], h, L=L[L["year"].isin(PART)])
                        r |= {"adv_part_pct": float(dm["rel_pct"]), "p1_part": float(dm["p1"])}
                    rs.append(r)
    for role in {r["role"] for r in rs}:
        for kind in {r["kind"] for r in rs}:
            ix = [i for i, r in enumerate(rs) if "p1" in r and r["role"] == role and r["kind"] == kind]
            if not ix:
                continue
            ph, pb = stats.holm(np.asarray([rs[i]["p1"] for i in ix], float), M_FAMILY), stats.holm(np.asarray([rs[i]["p_boot"] for i in ix], float), M_FAMILY)
            for i, a, b in zip(ix, ph, pb):
                rs[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": FS.status_of(float(a), rs[i]["p_boot"]), "adv_pct": 100 * (1 - rs[i]["m17_new"] / rs[i]["m17_base"])}
    return rs


def stat_table(rs: list) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rs]).rename(columns={"m17_new": "m17_hyb"}).reindex(columns=COLS)


def md_h(h: int, sr, st: pd.DataFrame, t, ver: bool = False) -> list:
    if sr is None:
        return [f"## h = {h}", "", "**Итог.** на dev ничего не принято → full цикла 12 не считался; резерв — прежний итог цикла 9–10 (`C9_FULL.md`, `C10_FULL.md`).", ""]
    key, ser, names, c2 = sr
    m, mp = t["m17"], t["m17_part"]
    s = st[st["h"] == h]
    bits = []
    for lab, (kind, sk) in labels(h, names).items():
        r = s[(s["ours"] == lab) & (s["role"] == "точная")]
        top = r.loc[r["m17_base"].idxmin()] if len(r) and r["m17_base"].notna().any() else None
        bits.append(f"**{lab}** ({kind}): М17 full шкалы О **{m[sk]:.4f}** (цель {tabs.GOAL[h]:.3f} **{'достигнута' if m[sk] <= tabs.GOAL[h] else 'не достигнута'}**, {100 * (m[sk] / tabs.GOAL[h] - 1):+.2f} %); "
                    f"часть 2022–2025 (справочно, не выбор) {mp[sk]:.4f}"
                    + (f"; сильнейшая точная самостоятельная — {top['model']} {top['m17_base']:.4f}; {lab} против неё {top['adv_pct']:+.2f} % (плюс — лучше), p DM {top['p1']:.4f}, Холм (m = {M_FAMILY}) {top['p_holm']:.4f}, "
                       f"бутстрап {top['p_boot']:.4f}, статус «{top['status']}»" if top is not None else ""))
    extra = ""
    if h == 1 and ver:
        extra = V2.k1_extra(t, c2)
    elif h == 1:
        extra = (f" B0 (HG C10) {m['B0']:.4f}; контроль к1 (`C1k`, ℓ5 ≡ 0) {m['C1k']:.4f}; к2 full ({c2['n']} перестановок блоками по {c2['block']}): p = {c2['p']:.3f} (не хуже HGT — {c2['n_le']} из {c2['n']}); к2 в решение не входит.")
    out = [f"## h = {h}", "", "**Итог.** " + "; ".join(bits) + "." + extra + f" Принято на dev (исследовательская, после просмотра, (114)); цель засчитывается только при принятом и достигнутом на full с проверками ((47)).", "",
           f"Строк full {len(key)}, вход другого горизонта у {sr[3]['n_in'] if c2 else len(key)}.", "",
           f"### {h}.1 М17 full 2017–2025 (шкала О), без 2022 (диагностика), 2022–2025 (справочно, (114)), D1; против цели и B0", R9.md(t["main"].drop(columns=["h"]), 4), "",
           f"### {h}.2 Против точных и рекомендованных самостоятельных моделей: DM (HLN, одностор.), Холм m = {M_FAMILY} по (вид × роль), бутстрап, статус; adv_part_pct и p1_part — часть 2022–2025 справочно (без поправки)",
           R9.md(s.drop(columns=["h", "data", "note"]), 5), "", f"### {h}.3 По годам (М17 года)", R9.md(t["years"], 4), "", f"### {h}.4 По бумагам (QLIKE 2017–2025)", R9.md(t["tick"], 4), ""]
    return out


def md_of(sts: pd.DataFrame, tls: dict, srs: dict, paths: dict, fsha: str, ver: bool = False) -> str:
    acc = [f"h{h}: {', '.join(sr[2])}" for h, sr in srs.items() if sr is not None]
    n = rep12.n_cycle()
    reg = next(r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T4C12") and r["scope"] == "full")
    rel = ", ".join(f"h{h} {FX.release_of(paths, h)}" for h in LD.HS)
    body = ["# Гибрид (команда 4), цикл 12, h = 1, 5, 22: итог на full, шкала О", "",
            f"Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (снимок C8, толкование (60)), 02.03.2026 и позже не читаются. Принято на dev: {', '.join(acc) if acc else 'ничего'}. "
            f"Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками (толкование (47)); числа SBER и панели — не подтверждение. Часть 2022–2025 печатается отдельной строкой по (114): окно просмотрено, справочно, не выбор. "
            f"Сравнение — точные и рекомендованные версии ((98), роли из манифестов выпуска FIX {rel}), Холм m = {M_FAMILY} по (вид × роль). N dev цикла — {n['всего']} пар (N Холма {n['N']}, по строкам `T4C12*` scope dev); "
            f"full-пары `T4C12H<h>.<имя>.full` — по принятым (в N dev не входят); регистрация full {reg['time']}, code_sha {reg['code_sha'][:12]}, params_sha {reg['params_sha'][:12]} (из записи). "
            f"FIX на момент записи: sha {fsha}. " + ("Выпуск R11 после этого исправления — интегратор (Ж-324 п. 4)." if ver else "FIX не выпускается: выпуск — интегратор после независимой проверки."), ""]
    for h in LD.HS:
        body += md_h(h, srs[h], sts, tls.get(h), ver)
    if ver:
        body.insert(2, "**Версия V2 — исправление по `VERIFY_C12` (Ж-324 п. 4, (131)).** Записанный `C12_FULL.md` (30.11, роли выпуска FIX R9) оставлен как есть; эта версия — новые файлы `C12_FULL_V2*`, "
                       "сравнение h5 — по ролям манифестов выпуска, записанного в шапке (точные по (126)); причины и числа — раздел «Исправление по VERIFY_C12» в конце. Решения на dev и ряды не менялись.\n")
        body += V2.section(tls, sts, paths, fsha)
    return "\n".join(body) + "\n"


def _csv(tls: dict, sts: pd.DataFrame) -> dict:
    cat = lambda k: pd.concat([t[k].assign(h=h) for h, t in tls.items()]).to_csv(index=False) if tls else ""  # noqa: E731
    return {"C12_FULL.csv": cat("main"), "C12_FULL_YEARS.csv": cat("years"), "C12_FULL_TICK.csv": cat("tick"), "C12_FULL_STATS.csv": sts.to_csv(index=False)}


def outputs(check: bool = False, ver: bool = False) -> dict:
    """Файлы full; `ver` — версия V2 (новые имена `C12_FULL_V2*`, исправление по VERIFY_C12; выпуск FIX — из шапки своего файла)."""
    srs = {h: series_of(h) for h in LD.HS}
    tls = {h: RF.tables(sr[0], sr[1], h) for h, sr in srs.items() if sr is not None}
    paths, fsha = FX.of_report(DOC / ("C12_FULL_V2.md" if ver else "C12_FULL.md"), check)                           # --check: FIX выпуска, записанного в шапке (архив), не живой (№ 178/215/222)
    with S.use_snapshot(FX.snapshot_of(paths)):
        sts = stat_table(stat_rows())                                                   # статистика — пересчётом из рядов, не из собственной таблицы отчёта
    out = {"C12_FULL.md": md_of(sts, tls, srs, paths, fsha, ver)} | _csv(tls, sts)
    return {k.replace("C12_FULL", "C12_FULL_V2", 1): v for k, v in out.items()} if ver else out
