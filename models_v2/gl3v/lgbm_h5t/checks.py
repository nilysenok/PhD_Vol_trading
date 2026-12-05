"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Пишут только --cover, --judge, --t19, --tail."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import checks as C5, judge, t19 as T19
from models_v2.gl3v.lgbm_h5t import feat, fit, spec, tables

REG_IDS = {"H5-50": "H5-50.md", "H5-52": "H5-52.md", "PORYADOK": "PORYADOK.md"}
ALLOWED = r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|h5t/|bars_10m_full/[A-Z0-9]+\.parquet|gipotezy_h5_r8/diag/SLOI\.csv|params_h5|config\.json"
FMT = "%.6f"
PIT_POINTS = (pd.Timestamp("2017-06-30"), pd.Timestamp("2019-12-27"), pd.Timestamp("2020-03-16"))


def order_problems(doc: Path = spec.DOC, out: Path = spec.OUT) -> list:
    """sha256 файлов регистрации = REGISTR.md; время регистрации раньше mtime любого файла обучения."""
    text, bad = (Path(doc) / "REGISTR.md").read_text(), []
    reg = pd.Timestamp(re.search(r"\| (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) MSK", text).group(1), tz="Europe/Moscow").timestamp()
    for cid, fn in REG_IDS.items():
        m = re.search(rf"\| {re.escape(cid)} \|[^|]*\| ([0-9a-f]{{64}}) \|", text)
        if m is None or hashlib.sha256((Path(doc) / fn).read_bytes()).hexdigest() != m.group(1):
            bad.append(f"{fn}: изменён после регистрации или не зарегистрирован")
    files = [p for p in Path(out).glob("*.h5.s*.a*.*") if p.suffix in (".parquet", ".json")] if Path(out).exists() else []
    return bad + [f"{p.name}: записан раньше регистрации" for p in files if p.stat().st_mtime - 1.0 < reg]


def guard_problems(Z: pd.DataFrame) -> list:
    """Отказ на t⁺ 2022-01-03 (`lgbm_h5b`), таблица признаков не позже границы dev, построение признаков с границей ≥ 2026-03-02 или 2022 — отказ."""
    bad = C5.guard_problems()
    bad += [f"таблица признаков: дата {Z['date'].max().date()} позже границы dev"] if Z["date"].max() > spec.CUT else []
    for late in (spec.NEVER, pd.Timestamp("2022-01-03")):
        try:
            feat.build(cut=late)
            bad.append(f"построение признаков с границей {late.date()} не отказало")
        except SystemExit:
            pass
    return bad


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def known(paths) -> int:
    """Первая строка счёта: B0 (свои обучения) против сохранённых dev-рядов GF175; М17 dev GF175 и H5-7.SREZ."""
    from models_v2.gl3v.lgbm_h5a import score
    P, A = judge.base_world(paths, [])
    raw, _ = fit.load_raw("B0", paths)
    worst = 0.0
    for s, d in zip(spec.SEEDS, raw):
        sv = pd.read_parquet(paths.series(s), columns=["date", "ticker", "f"])
        sv["date"] = pd.to_datetime(sv["date"])
        m = d.merge(sv, on=["date", "ticker"], how="left", suffixes=("", "_s"))
        dd = float("inf") if m["f_s"].isna().any() else float(np.abs(np.log(m["f"]) - np.log(m["f_s"])).max())
        print(f"known: зерно {s}: строк {len(d)}, max |Δ ln f| = {dd}")
        worst = max(worst, dd)
    fr = judge.staged_frames(raw, P, A)
    mb, mv = score.m17_frames(fr, "F"), score.m17_frames(fr, "G")
    print(f"known: М17 dev GF175 {mb:.10f} (ref {spec.REF_DEV_BASE:.10f}); H5-7 {mv:.6f} (ref {spec.REF_DEV})")
    ok = worst <= spec.LNF_TOL and abs(mb - spec.REF_DEV_BASE) <= spec.M17_TOL and abs(mv - spec.REF_DEV) <= spec.M17_TOL
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def judge_known(paths) -> int:
    """Судья на B0 → H5-7 даёт числа круга 2 (допуск 0,005 п. п.)."""
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(fit.load_raw("B0", paths)[0], P, A)
    m, S = judge.metrics(fr, fr), spec.S5
    bad = [k for k, v in S.JUDGE_REF.items() if (m[k] != v if isinstance(v, int) else abs(m[k] - v) > 0.005)]
    bad += [f"год {y}" for y, v in zip(spec.YEARS, S.JUDGE_YEARS) if abs(m[f"год {y}, %"] - v) > 0.005]
    bad += [f"зерно {s}" for s, v in zip(spec.SEEDS, S.JUDGE_SEEDS) if abs(m[f"зерно {s}, %"] - v) > 0.005]
    bad += [] if abs(m["p DM"] - S.JUDGE_P) <= 5e-5 else ["p DM"]
    print("judge:", f"эффект {m['эффект dev, %']:.3f} %, лет {m['лет лучше из 5']}, бумаг {m['бумаг лучше из 17']}, p DM {m['p DM']:.4f}", "расхождения:", bad or "нет")
    print("judge: OK" if not bad else "judge: РАСХОЖДЕНИЕ")
    return 0 if not bad else 1


def check_t19(paths) -> int:
    log: list = []
    P, A = judge.base_world(paths, log)
    ok, line = T19.check_known(fit.load_raw("B0", paths)[0], P, A, paths, log)
    print("t19:", line)
    try:
        T19.run_stage("H5-50", False, [], P, A)
        ok = False
    except SystemExit:
        pass
    print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def t19_accepted(paths) -> int:
    """Тест 2019 у принятых строк (по записанной STUPENI.csv); непринятые не считаются."""
    acc = tables.accepted_list()
    if not acc:
        print("t19: принятых строк нет — тест 2019 не считался")
        return 0
    P, A = judge.base_world(paths, [])
    res = []
    for stage, row in acc:
        r = T19.run_stage(stage, True, tables.raw_row(stage, row, paths), P, A)
        print(f"t19 {stage} / {row}: {r}")
        res.append({"ступень": stage, "строка": row, **r})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "T19.csv", index=False, float_format=FMT)
    return 0


def tail_accepted(paths) -> int:
    """Описательно у принятых: 85 строк хвоста 2019 и MTLR (`lgbm_h5v.tail.describe`, импорт)."""
    from models_v2.gl3v.lgbm_h5v.tail import describe
    acc = tables.accepted_list()
    if not acc:
        print("tail: принятых строк нет — описание не требуется")
        return 0
    P, A = judge.base_world(paths, [])
    base, res = judge.staged_frames(fit.load_raw("B0", paths)[0], P, A), []
    for stage, row in acc:
        d = describe(base, judge.staged_frames(tables.raw_row(stage, row, paths), P, A))
        print(f"tail {stage} / {row}:", d)
        res.append({"ступень": stage, "строка": row, **d})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "TAIL.csv", index=False, float_format=FMT)
    return 0


def check_feat(paths) -> int:
    """Таблица листа = свежей сборке = `r8feat.build()` (все 13 признаков, нужные столбцы); PIT на реальных данных (3 точки), мутант +1 день ловится; чтения — только разрешённые."""
    FT = feat.ft()
    Z, fresh = feat.table(), feat.build()
    cols = [c for c in fresh.columns if c not in ("date", "ticker")]
    d_cache, d_full = feat.max_diff(Z, fresh, cols), feat.max_diff(fresh, FT.build().sort_values(["ticker", "date"]).reset_index(drop=True), cols)
    res = feat.pit_problems(PIT_POINTS)
    bad = reads_problems([{"file": f} for f in sorted(set(FT.K.READS))])
    ok = d_cache == 0.0 and d_full == 0.0 and feat.pit_ok(res) and not bad
    print(f"feat: столбцов {len(cols)}; кэш ZT = свежей сборке: max |Δ| {d_cache:.2e}; = r8feat.build(): {d_full:.2e}; " + "; ".join(f"{k}: {v:.2e}" for k, v in res.items()) + f"; чтений {len(set(FT.K.READS))}, замечаний {bad or 'нет'}")
    print("feat: OK" if ok else "feat: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def cover(paths) -> int:
    w = fit.world(paths)
    T = tables.cover_table(w)
    Path(spec.TABLES).mkdir(parents=True, exist_ok=True)
    T.to_csv(Path(spec.TABLES) / "COVER.csv", index=False, float_format=FMT)
    print(T.to_string())
    ok = int(T[T["срез"].str.startswith("оценка")]["пусто"].sum()) == 0
    print("cover: OK" if ok else "cover: на строках оценки есть пустые")
    return 0 if ok else 1


def run(mode: str, arg, paths) -> int:
    simple = {"--known": known, "--check-judge": judge_known, "--check-t19": check_t19, "--t19": t19_accepted, "--tail": tail_accepted, "--check-feat": check_feat, "--cover": cover}
    if mode in simple:
        return simple[mode](paths)
    if mode == "--check-order":
        bad = order_problems()
        print("order: OK" if not bad else f"order: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    if mode == "--status":
        rows, total, stale = fit.status(paths)
        for r in rows:
            print(r)
        print(f"всего моделей бустинга {total} из {spec.N_MODELS}, устаревших {stale}")
        return 0 if total == spec.N_MODELS and stale == 0 and all(r["done"] == 9 for r in rows) else 1
    if mode == "--check-guard":
        w = fit.world(paths)
        bad = guard_problems(w.Z)
        print(f"guard: max t⁺ в парах {w.pr['tp'].max().date()}, max дата {w.pr['date'].max().date()}, таблица признаков до {w.Z['date'].max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    return tables.run(mode, paths)
