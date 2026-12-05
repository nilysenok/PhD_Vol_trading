"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Пишут только --judge, --t19, --tail."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import checks as C5, judge, t19 as T19
from models_v2.gl3v.lgbm_h5c import rows as R5
from models_v2.gl3v.lgbm_h5l import fit, frames, spec, tables

REG_IDS = {"H5-62": "H5-62.md", "H5-63": "H5-63.md", "H5-64": "H5-64.md", "PORYADOK": "PORYADOK.md"}
ALLOWED = r"features_all|features_pit_v3|GF175_dev_s|GF175\.t19\.s|PARY\.csv|params_h5|config\.json|h5l/"
FMT = "%.6f"
KNOWN_STEPS = (("B0W", "B0", 2019, 42, (2019, 2020)), ("B0XW", "B0X", 2017, 42, (2017, 2018)))  # (обёртка, ряд lgbm_h5c, якорь, зерно, годы шага)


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
    """Отказ на t⁺ 2022-01-03; пары и цели окон не позже границы dev по датам строк; загрузка ряда с датой после границы — отказ."""
    bad = C5.guard_problems()
    bad += [f"пары: t⁺ {w.pr['tp'].max().date()} позже границы dev"] if w.pr["tp"].max() > spec.CUT else []
    for wd, (_, tpw) in w.win.items():
        if np.nanmax(tpw.astype("int64")) > spec.CUT.value and not np.isnat(tpw).all():
            bad.append(f"окно {wd}: конец окна позже границы dev")
    return bad


def reads_problems(log: list) -> list:
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def wrapper_diff(w, cid: str, base_id: str, A: int, seed: int, years: tuple, paths) -> float:
    """max |Δ ln f| шага обёртки (конфигурация cid) к сохранённому ряду `lgbm_h5c` (base_id) на строках годов шага; нет строки — inf."""
    got = fit.step(spec.CONFIGS[cid], w, A, seed)["test"]
    ref = fit.load_raw(base_id, paths)[0][spec.SEEDS.index(seed)]
    ref = ref[ref["date"].dt.year.isin(years)]
    m = got.merge(ref[["date", "ticker", "f"]], on=["date", "ticker"], how="outer", suffixes=("", "_ref"), indicator=True)
    return float("inf") if (m["_merge"] != "both").any() else float(np.abs(np.log(m["f"]) - np.log(m["f_ref"])).max())


def known(paths) -> int:
    """Первая строка счёта: М17 dev GF175 (B0) и H5-7.SREZ; обёртка листа воспроизводит шаги B0 и B0X побитно."""
    from models_v2.gl3v.lgbm_h5a import score
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(fit.load_raw("B0", paths)[0], P, A)
    mb, mv = score.m17_frames(fr, "F"), score.m17_frames(fr, "G")
    print(f"known: М17 dev GF175 {mb:.10f} (ref {spec.REF_DEV_BASE:.10f}); H5-7 {mv:.6f} (ref {spec.REF_DEV})")
    w, worst = fit.world(paths), 0.0
    for cid, base_id, A_, seed, years in KNOWN_STEPS:
        d = wrapper_diff(w, cid, base_id, A_, seed, years, paths)
        print(f"known: обёртка {cid} (якорь {A_}, зерно {seed}) против {base_id}: max |Δ ln f| = {d}")
        worst = max(worst, d)
    ok = worst <= spec.LNF_TOL and abs(mb - spec.REF_DEV_BASE) <= spec.M17_TOL and abs(mv - spec.REF_DEV) <= spec.M17_TOL
    print("known: DONE" if ok else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def check_base(paths) -> int:
    """Эффект исключения пар IRAO на базе: B0X к H5-7.SREZ (и под КЛ1 к GF175), числом."""
    P, A = judge.base_world(paths, [])
    base, bx = (judge.staged_frames(fit.load_raw(c, paths)[0], P, A) for c in ("B0", "B0X"))
    r = R5.reference(base, bx, spec.LABEL["B0X"])
    n = [m["n_excluded"] for m in fit.load_raw("B0X", paths)[1]]
    print(f"base: B0X (исключено пар по шагам {n}) М17 dev КЛ1 {r['М17 dev КЛ1']:.6f}, срез {r['М17 dev срез']:.6f}; эффект к H5-7.SREZ {r['эффект к H5-7, %']:+.4f} %; эффект КЛ1 к GF175 {r['эффект КЛ1 к GF175, %']:+.4f} %")
    ok = abs(r["эффект к H5-7, %"]) < 0.005 and set(n) <= {23, 0} and max(n) == 23
    print("base: OK" if ok else "base: РАСХОЖДЕНИЕ (эффект исключения не 0,00 %)")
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
        t19_stage("H5-62", "сама", False, paths)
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
    ens, kl1 = tables.row_def(stage, label)
    return frames.t19_row(fit.load_raw(stage, paths)[0], fit.load_raw("B0", paths)[0], P, A, ens, kl1)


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
        ens, kl1 = tables.row_def(stage, label)
        d = describe(base, frames.row_frames(fit.load_raw(stage, paths)[0], base_raw, P, A, ens, kl1, base))
        print(f"tail {stage} / {label}:", d)
        res.append({"ступень": stage, "строка": label, **d})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "TAIL.csv", index=False, float_format=FMT)
    return 0


def run(mode: str, arg, paths) -> int:
    simple = {"--known": known, "--check-base": check_base, "--check-judge": judge_known, "--check-t19": check_t19, "--t19": t19_accepted, "--tail": tail_accepted}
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
