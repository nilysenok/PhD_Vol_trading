"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Пишут только --judge, --t19, --tail."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import checks as C5, judge, t19 as T19
from models_v2.gl3v.lgbm_h5c import inputs as I5C
from models_v2.gl3v.lgbm_h5l import checks as C5L, frames
from models_v2.gl3v.lgbm_h5n import fit, spec, tables

REG_IDS = {"H5-70": "H5-70.md", "H5-71": "H5-71.md", "PORYADOK": "PORYADOK.md"}
ALLOWED = r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|FEATURES\.parquet|PARY\.csv|params_h5|config\.json|h5n/"
FMT = "%.6f"
KNOWN_STEPS = ((2019, 42, (2019, 2020)), (2017, 42, (2017, 2018)))  # (якорь, зерно, годы шага): обёртка B0W против ряда B0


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


def guard_problems(w) -> list:
    """Отказ на t⁺ 2022-01-03 (`lgbm_h5b`); пары не позже границы dev; у контроля N в оценке (2017+) нет строк без соседа."""
    bad = C5.guard_problems()
    bad += [f"пары: t⁺ {w.pr['tp'].max().date()} позже границы dev"] if w.pr["tp"].max() > spec.CUT else []
    if w.miss.any() and w.pr.loc[w.miss, "date"].max() >= pd.Timestamp("2017-01-01"):
        bad.append("строка без соседа в окне оценки")
    return bad


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def wrapper_diff(w, A: int, seed: int, years: tuple, paths) -> float:
    """max |Δ ln f| шага обёртки B0W (параметры выключены) к сохранённому ряду B0 (`lgbm_h5c`) на строках годов шага; нет строки — inf."""
    got = fit.step(spec.CONFIGS["B0W"], w, A, seed)["test"]
    ref = fit.load_raw("B0", paths)[0][spec.SEEDS.index(seed)]
    ref = ref[ref["date"].dt.year.isin(years)]
    m = got.merge(ref[["date", "ticker", "f"]], on=["date", "ticker"], how="outer", suffixes=("", "_ref"), indicator=True)
    return float("inf") if (m["_merge"] != "both").any() else float(np.abs(np.log(m["f"]) - np.log(m["f_ref"])).max())


def known(paths) -> int:
    """Первая строка счёта: М17 dev GF175 (B0) и H5-7.SREZ; путь листа с выключенными параметрами воспроизводит шаги B0 побитно."""
    from models_v2.gl3v.lgbm_h5a import score
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(fit.load_raw("B0", paths)[0], P, A)
    mb, mv = score.m17_frames(fr, "F"), score.m17_frames(fr, "G")
    print(f"known: М17 dev GF175 {mb:.10f} (ref {spec.REF_DEV_BASE:.10f}); H5-7 {mv:.6f} (ref {spec.REF_DEV})")
    w, worst = fit.world(paths), 0.0
    for A_, seed, years in KNOWN_STEPS:
        d = wrapper_diff(w, A_, seed, years, paths)
        print(f"known: путь листа с выключенными параметрами (якорь {A_}, зерно {seed}) против B0: max |Δ ln f| = {d}")
        worst = max(worst, d)
    ok = worst <= spec.LNF_TOL and abs(mb - spec.REF_DEV_BASE) <= spec.M17_TOL and abs(mv - spec.REF_DEV) <= spec.M17_TOL
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def check_control(paths) -> int:
    """Контроль N на реальных данных: матрица соседа = матрица соседней бумаги на ту же дату (500 строк по выборке), своих признаков нет, строк без соседа ≤ 27 и все до 2017."""
    w = fit.world(paths)
    pr, rng, bad = w.pr, np.random.default_rng(7), []
    key = {(d, t): i for i, (d, t) in enumerate(zip(pr["date"], pr["ticker"]))}
    for i in rng.choice(np.flatnonzero(~w.miss), 500, replace=False):
        j = key[(pr["date"].iat[i], I5C.neighbor(pr["ticker"].iat[i]))]
        if not np.array_equal(w.Xn[i], w.X15[j]) or pr["ticker"].iat[j] == pr["ticker"].iat[i]:
            bad.append(i)
    same = float((w.Xn[~w.miss] == w.X15[~w.miss]).all(axis=1).mean())
    print(f"control: строк без соседа {int(w.miss.sum())} (последняя {pr.loc[w.miss, 'date'].max().date()}); расхождений в выборке {len(bad)}; доля строк, где вход соседа = своему: {same:.4f}")
    ok = not bad and int(w.miss.sum()) <= spec.N_DEFICIT_MAX and same < 0.001
    print("control: OK" if ok else "control: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def check_t19(paths) -> int:
    log: list = []
    P, A = judge.base_world(paths, log)
    ok, line = T19.check_known(fit.load_raw("B0", paths)[0], P, A, paths, log)
    print("t19:", line)
    try:
        t19_stage("H5-70", "сама", False, paths)
        ok = False
    except SystemExit:
        pass
    print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


def t19_stage(stage: str, label: str, accepted: bool, paths) -> dict:
    """Тест 2019 строки принятой ступени; у непринятой — отказ без счёта и без чтения рядов."""
    if not accepted:
        raise SystemExit(f"отказ: {stage} / {label} не принята по (i)–(vii) — тест 2019 у непринятых строк не считается")
    P, A = judge.base_world(paths, [])
    return frames.t19_row(fit.load_raw(stage, paths)[0], fit.load_raw("B0", paths)[0], P, A, tables.row_def(label), True)


def t19_accepted(paths) -> int:
    acc = tables.accepted_list()
    if not acc:
        print("t19: принятых строк нет — тест 2019 не считался")
        return 0
    res = []
    for stage, label in acc:
        r = t19_stage(stage, label, True, paths)
        print(f"t19 {stage} / {label}: {r}")
        res.append({"ступень": stage, "строка": label, **r})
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
    base_raw = fit.load_raw("B0", paths)[0]
    base, res = judge.staged_frames(base_raw, P, A), []
    for stage, label in acc:
        d = describe(base, frames.row_frames(fit.load_raw(stage, paths)[0], base_raw, P, A, tables.row_def(label), True, base))
        print(f"tail {stage} / {label}:", d)
        res.append({"ступень": stage, "строка": label, **d})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "TAIL.csv", index=False, float_format=FMT)
    return 0


def run(mode: str, arg, paths) -> int:
    simple = {"--known": known, "--check-judge": C5L.judge_known, "--check-control": check_control, "--check-t19": check_t19, "--t19": t19_accepted, "--tail": tail_accepted}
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
        return 0 if total == spec.N_MODELS and stale == 0 and all(r["done"] == r["of"] for r in rows) else 1
    if mode == "--check-guard":
        w = fit.world(paths)
        bad = guard_problems(w)
        print(f"guard: max t⁺ в парах {w.pr['tp'].max().date()}, max дата {w.pr['date'].max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    return tables.run(mode, paths)
