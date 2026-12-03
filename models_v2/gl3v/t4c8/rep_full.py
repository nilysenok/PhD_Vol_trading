"""Р6-K8E, K8-6: отчёт full `C8_FULL.md` и таблицы `C8_FULL*.csv` цикла 8 (шкала О, 2017–2025, ключи FIX = снимок цикла 5); вызывается из `rep.py`.

Full — только принятое на dev: ряд читается из `T4C8H<h>.F.full_h<h>.parquet` (`run_full calc`, пара `T4C8H<h>.F.full` зарегистрирована до счёта); непринятое — F ≡ B0, новых расчётов нет.
Рядом всегда печатается часть 2022–2025 отдельной строкой (толкование (114): вне окна выбора, справочно, не выбор).
Сравнение — `stat` без правки (импорт): точные версии HAR-J, XGBoost, LightGBM (`final_rows.base_frames`, (98)), DM Ньюи–Уэста (HLN, одностороннее «F лучше»), бутстрап, Холм m = 9 (3 h × 3 модели, семейство H1).
FIX читается только для самостоятельных моделей; sha трёх файлов — в шапке `C8_FULL.md`. Если FIX переиздан после записи, `--check` пересчитывает статистику под манифестом выпуска с записанным sha из архива `FIX/arhiv` (классы № 178/215); нет архива — отказ."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, stats
from models_v2.gl3v.stat import core, final_rows as FR, final_stat as FS, series as S
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c9 import repfix9 as FX
from models_v2.gl3v.t4c8 import ladder as LD, rep_tab as T, run_full as RF

DOC = C2.ROOT / "docs/otchety/gl3v/T4/C8"
MODELS = ("HAR-J", "XGBoost", "LightGBM")
M_FAMILY = 9
PART = (2022, 2023, 2024, 2025)
COLS = ["h", "model", "base", "m17_hyb", "m17_base", "adv_pct", "T", "dm_hln", "p1", "p_holm", "p_boot", "p_boot_holm", "ci_lo", "ci_hi", "status", "adv_part_pct", "p1_part", "data", "note"]


def fix_sha() -> str:
    return hashlib.sha256("".join(f"{h}:{C2.sha_file(S.FIX / f'FIX_h{h}.json')}" for h in LD.HS).encode()).hexdigest()[:16]


def series_of(h: int, out=RF.T4) -> tuple:
    """(ключ, ряды ln для таблиц, F-ступень): B0, компоненты, F — из файла full и снимка (pin sha); не принято — None."""
    try:
        RF.accepted(h, out)
    except RF.NotAccepted:
        return None
    df, meta = RF.read_series(h, out)
    key, s = RF.snap(h, out)
    if meta.get("id") != RF.pair_id(h) or not (df["date"].to_numpy() == key["date"].to_numpy()).all() or not (df["ticker"].to_numpy() == key["ticker"].to_numpy()).all():
        raise C2.SpecMismatch(f"h{h}: файл full не по ключу снимка цикла 5 или чужая шапка")
    c = {k: df[k].to_numpy(float) for k in df.columns if k.startswith("l") and k != "lnf"}
    base = {1: {"B0": c.get("lb0"), "LIN": c.get("llin")}, 5: {"B0": c.get("lanc"), "F0": c.get("lf0"), "L": c.get("ll")}, 22: {"B0": c.get("lb0"), "X": c.get("lx")}}[h]
    return key, {**base, "F": df["lnf"].to_numpy(float)}, RF.RECIPE[h]


def frame(key: pd.DataFrame, lf) -> list:
    d = pd.DataFrame({"date": pd.to_datetime(key["date"]), "ticker": key["ticker"].to_numpy(), "rv": key["y"].to_numpy(float), "f": np.exp(np.asarray(lf, float))})
    return [d[d["date"].dt.year.between(2017, S.LAST)].reset_index(drop=True)]


def stat_rows() -> list:
    """F против точных версий HAR-J, XGBoost, LightGBM (по принятым h); Холм по m = 9 и по бутстрапу."""
    rs = []
    for h in LD.HS:
        sr = series_of(h)
        if sr is None:
            continue
        key, ser, _ = sr
        hy = frame(key, ser["F"])
        for m in MODELS:
            fr, bid = FR.base_frames(h, m, "full", "exact")
            r = FR.compare(dict(h=h, model=m, base=bid), lambda hy=hy: hy, lambda fr=fr: fr, h, "full", keep_L=True)
            L = r.pop("_L", None)
            if L is not None:
                p = L[L["year"].isin(PART)]
                dm = core.dm_m17([], [], h, L=p)
                r |= {"adv_part_pct": float(dm["rel_pct"]), "p1_part": float(dm["p1"])}
            rs.append(r)
    ix = [i for i, r in enumerate(rs) if "p1" in r]
    ph, pb = stats.holm(np.asarray([rs[i]["p1"] for i in ix], float), M_FAMILY), stats.holm(np.asarray([rs[i]["p_boot"] for i in ix], float), M_FAMILY)
    for i, a, b in zip(ix, ph, pb):
        rs[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status": FS.status_of(float(a), rs[i]["p_boot"]), "adv_pct": 100 * (1 - rs[i]["m17_new"] / rs[i]["m17_base"])}
    return rs


def stat_table(rs: list) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rs]).rename(columns={"m17_new": "m17_hyb"}).reindex(columns=COLS)


def tables(key: pd.DataFrame, ser: dict, h: int) -> dict:
    t = tabs.tables(key, ser, "full")
    L, names = t["L"], list(ser)
    t["m17_part"] = M17.m17(M17.per_ticker(L, names, PART))
    m = t["m17"]
    t["main"] = pd.DataFrame([dict(h=h, series=n, m17=m[n], m17_no2022=t["m17_no2022"][n], m17_2022_25=t["m17_part"][n], d1=t["d1"][n], vs_goal_pct=100 * (m[n] / tabs.GOAL[h] - 1),
                                   vs_B0_pct=100 * (m[n] / m["B0"] - 1), vs_B0_part_pct=100 * (t["m17_part"][n] / t["m17_part"]["B0"] - 1)) for n in names])
    return t


def md_h(h: int, sr, st: pd.DataFrame, t: dict | None) -> list:
    if sr is None:
        return [f"## h = {h}", "", f"**Итог.** на dev ничего не принято → F ≡ B0 (резерв, толкование (47)); full не считался, строка в таблицы достижения целей не входит.", ""]
    key, ser, f = sr
    u, m, s = T.load_unit(h), t["m17"], st[st["h"] == h].set_index("model")
    top = s["m17_base"].idxmin()
    mp = t["m17_part"]
    bits = [f"принят на dev F = {f}" + (" («исследовательская, после просмотра», (114))" if f in T.FIX_NOTE.values() else ""), f"М17 full шкалы О **{m['F']:.4f}** (цель {tabs.GOAL[h]:.3f} "
            f"**{'достигнута' if m['F'] <= tabs.GOAL[h] else 'не достигнута'}**, {100 * (m['F'] / tabs.GOAL[h] - 1):+.2f} %)", f"B0 {m['B0']:.4f} (F против B0 {100 * (m['F'] / m['B0'] - 1):+.2f} %, минус — F лучше)", f"часть 2022–2025 (справочно, не выбор): F {mp['F']:.4f}, B0 {mp['B0']:.4f}"]
    r = s.loc[top]
    bits.append(f"сильнейшая самостоятельная (точная) — {top} {r['m17_base']:.4f}; F против неё {r['adv_pct']:+.2f} % (плюс — F лучше), p DM {r['p1']:.4f}, Холм (m = {M_FAMILY}) {r['p_holm']:.4f}, "
                f"бутстрап {r['p_boot']:.4f}, статус «{r['status']}»")
    out = [f"## h = {h}", "", "**Итог.** " + "; ".join(bits) + ".", ""]
    if h == 22 and not u["s2"]:
        out += [f"HK22 на dev не принят: {'смешивание ML-каналов; эконометрическая часть h22 вклада не показала'}. Риск переноса: X `T2S2.K3` на full {s.loc['XGBoost', 'm17_base']:.4f} против L (B0) {m['B0']:.4f} — число печатается как есть, выбор по full запрещён (70).", ""]
    out += [f"### {h}.1 М17 full 2017–2025 (шкала О), без 2022 (диагностика), 2022–2025 (справочно, (114)), D1; против цели и B0", T.md(t["main"].drop(columns=["h"]), 4), "",
            f"### {h}.2 F против точных самостоятельных моделей: DM (HLN, одностор.), Холм m = {M_FAMILY}, бутстрап, статус; adv_part_pct и p1_part — часть 2022–2025 справочно (без поправки)",
            T.md(st[st["h"] == h].drop(columns=["h", "data", "note"]), 5), "", f"### {h}.3 По годам (М17 года)", T.md(t["years"], 4), "", f"### {h}.4 По бумагам (QLIKE 2017–2025)", T.md(t["tick"], 4), ""]
    return out


def md_of(sts: pd.DataFrame, tls: dict, srs: dict, fsha: str) -> str:
    acc = [f"h{h}: {sr[2]}" for h, sr in srs.items() if sr is not None]
    body = ["# Гибрид (команда 4), цикл 8, h = 1, 5, 22: итог на full, шкала О", "",
            f"Статус: **исследовательский результат**; full 2017–2025 — оценка только принятого на dev (Ж-315, (70)); ключи FIX (снимок цикла 5, толкование (60)), 02.03.2026 и позже не читаются. "
            f"Принято на dev: {', '.join(acc) if acc else 'ничего'}. Цель гибрида засчитывается только при принятой ступени и достижении на full с проверками (толкование (47)); числа SBER и панели — не подтверждение. "
            f"Часть 2022–2025 печатается отдельной строкой по (114): окно просмотрено, справочно, не выбор. Сравнение — точные версии (98), Холм m = {M_FAMILY}. "
            f"N dev цикла — {T.n_dev()['всего']} (обе серии, (118)); full-пары `T4C8H<h>.F.full` — по принятым. FIX на момент записи: sha {fsha}. FIX не выпускается: выпуск R8 — интегратор после независимой проверки.", ""]
    for h in LD.HS:
        body += md_h(h, srs[h], sts, tls.get(h))
    return "\n".join(body) + "\n"


def outputs(check: bool = False) -> dict:
    srs = {h: series_of(h) for h in LD.HS}
    tls = {h: tables(sr[0], sr[1], h) for h, sr in srs.items() if sr is not None}
    csv_p, md_p = DOC / "C8_FULL_STATS.csv", DOC / "C8_FULL.md"
    fsha = fix_sha()
    if check and csv_p.exists() and md_p.exists():
        rec = next((ln.split("sha ")[1].split(" ")[0].rstrip(".") for ln in md_p.read_text(encoding="utf-8").splitlines() if "FIX на момент записи" in ln), "")
        if rec and rec != fsha:                                                         # FIX переиздан после записи: статистика — пересчёт под манифестом своего выпуска (архив по sha шапки); нет архива — `FixNotFound`
            with S.use_snapshot(FX.snapshot_of(FX.resolve(rec))):
                sts = stat_table(stat_rows())
            return {"C8_FULL.md": md_of(sts, tls, srs, rec)} | _csv(tls, sts)
    sts = stat_table(stat_rows())
    return {"C8_FULL.md": md_of(sts, tls, srs, fsha)} | _csv(tls, sts)


def _csv(tls: dict, sts: pd.DataFrame) -> dict:
    cat = lambda k: pd.concat([t[k].assign(h=h) for h, t in tls.items()]).to_csv(index=False) if tls else ""  # noqa: E731
    return {"C8_FULL.csv": cat("main"), "C8_FULL_YEARS.csv": cat("years"), "C8_FULL_TICK.csv": cat("tick"), "C8_FULL_STATS.csv": sts.to_csv(index=False)}
