"""Проверки листа (гейты GATES.md) и режимы CLI, кроме обучения. Пишут только --judge, --t19, --tail."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C
from models_v2.gl3v.lgbm_h5l import checks as C5L, frames
from models_v2.gl3v.lgbm_h5n import checks as CN
from models_v2.gl3v.lgbm_h5q import fit, spec, tables

REG_IDS = {"H5-72": "H5-72.md", "PORYADOK": "PORYADOK.md"}
ALLOWED = CN.ALLOWED + r"|h5q/"
FMT = "%.6f"
KNOWN_STEPS = CN.KNOWN_STEPS  # (якорь, зерно, годы шага): обёртка B0W против ряда B0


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


def reads_problems(log: list) -> list:
    """Запрещённые имена и неразрешённые файлы в журнале чтений (`lgbm_h5b.checks.BANNED`)."""
    bad = [f"запрещённое имя в чтении: {r['file']}" for r in log if any(b in Path(r["file"]).name for b in CN.C5.BANNED)]
    return bad + [f"неразрешённый файл: {r['file']}" for r in log if not re.search(ALLOWED, r["file"])]


def wrapper_diff(w, A: int, seed: int, years: tuple, paths) -> float:
    """max |Δ ln f| шага обёртки B0W (сырые входы, параметры выключены) к ряду B0 (`lgbm_h5c`) на строках годов шага; нет строки — inf."""
    got = fit.step(spec.CONFIGS["B0W"], w, A, seed)["test"]
    ref = F5C.load_raw("B0", paths)[0][spec.SEEDS.index(seed)]
    ref = ref[ref["date"].dt.year.isin(years)]
    m = got.merge(ref[["date", "ticker", "f"]], on=["date", "ticker"], how="outer", suffixes=("", "_ref"), indicator=True)
    return float("inf") if (m["_merge"] != "both").any() else float(np.abs(np.log(m["f"]) - np.log(m["f_ref"])).max())


def known(paths) -> int:
    """Первая строка счёта: М17 dev GF175 (B0) и H5-7.SREZ; путь листа (сырые входы, параметры выключены) воспроизводит шаги B0 побитно."""
    from models_v2.gl3v.lgbm_h5a import score
    P, A = judge.base_world(paths, [])
    fr = judge.staged_frames(F5C.load_raw("B0", paths)[0], P, A)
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


def tree_signature(m) -> list:
    """По деревьям: списки (признак разбиения, число строк в узле) обхода в глубину и числа строк листьев — структура разбиений без порогов."""
    out = []
    for t in m.booster_.dump_model()["tree_info"]:
        sig, stack = [], [t["tree_structure"]]
        while stack:
            nd = stack.pop()
            if "leaf_index" in nd:
                sig.append(("leaf", nd.get("leaf_count")))
            else:
                sig.append((nd["split_feature"], nd["internal_count"]))
                stack += [nd["right_child"], nd["left_child"]]
        out.append(sig)
    return out


def ln_equivalence(X: np.ndarray, y: np.ndarray, rows: np.ndarray, te: np.ndarray, p: dict, tf=None) -> dict:
    """GF175 без линейных листьев на сырых и на преобразованных (по умолчанию ln) входах: число деревьев с той же структурой разбиений, max |Δ| прогноза строк обучения, среднее и max |Δ| прогноза строк оценки (ln f)."""
    Z = (tf or fit.ln_in)(X)
    a, b = lgb.LGBMRegressor(**p).fit(X[rows], y[rows]), lgb.LGBMRegressor(**p).fit(Z[rows], y[rows])
    sa, sb = tree_signature(a), tree_signature(b)
    d_tr, d_te = np.abs(a.predict(X[rows]) - b.predict(Z[rows])), np.abs(a.predict(X[te]) - b.predict(Z[te]))
    return {"trees": len(sa), "same_trees": sum(x == y_ for x, y_ in zip(sa, sb)), "max_train": float(d_tr.max()), "mean_eval": float(d_te.mean()), "max_eval": float(d_te.max()), "share_eval_diff": float((d_te > 1e-9).mean())}


def check_ln(paths) -> int:
    """Реальные данные, якорь 2017, зерно 42: GF175 на сырых и на ln-входах — те же ли разбиения, расхождение прогноза строк оценки (2017–2018) числом; контроль причины — монотонное преобразование,
    сохраняющее нуль (корень): LightGBM держит нуль входа в отдельном бине, ln уводит нулевую массу в −13,8 и меняет границы бинов. Четыре обучения без сохранения."""
    w, sp, A = fit.world(paths), T5.gf_spec(), 2017
    rows, _ = fit.FN.train_rows(spec.CONFIGS["B0W"], w, A, sp)
    te = w.pr.index[w.pr["date"].dt.year.isin((2017, 2018))].to_numpy()
    res = {}
    for name, tf in (("ln", fit.ln_in), ("корень (сохраняет нуль; контроль причины)", lambda X: np.sqrt(np.maximum(X, 0.0)))):
        r = res[name] = ln_equivalence(w.X15, w.y, rows, te, F5C.params(sp, 42, A), tf)
        print(f"ln-equivalence [{name}]: деревьев {r['trees']}, с той же структурой разбиений {r['same_trees']}; max |Δ| прогноза строк обучения {r['max_train']:.3g}; "
              f"строки оценки: среднее |Δ ln f| {r['mean_eval']:.3g}, max {r['max_eval']:.3g}, доля строк с расхождением {r['share_eval_diff']:.3f}")
    r = res["ln"]
    ok = r["same_trees"] == r["trees"] and r["max_train"] <= spec.LNF_TOL
    print("ln-equivalence: OK" if ok else "ln-equivalence: РАСХОЖДЕНИЕ (раскрыть числом, не стоп)")
    return 0 if ok else 1


def t19_stage(stage: str, label: str, accepted: bool, paths) -> dict:
    """Тест 2019 строки принятой ступени; у непринятой — отказ без счёта и без чтения рядов."""
    if not accepted:
        raise SystemExit(f"отказ: {stage} / {label} не принята по (i)–(vii) — тест 2019 у непринятых строк не считается")
    P, A = judge.base_world(paths, [])
    return frames.t19_row(fit.load_raw(stage, paths)[0], fit.load_raw("B0", paths)[0], P, A, tables.row_def(label), True)


def check_t19(paths) -> int:
    from models_v2.gl3v.lgbm_h5b import t19 as T19
    log: list = []
    P, A = judge.base_world(paths, log)
    ok, line = T19.check_known(F5C.load_raw("B0", paths)[0], P, A, paths, log)
    print("t19:", line)
    try:
        t19_stage("H5-72", "сама", False, paths)
        ok = False
    except SystemExit:
        pass
    print("t19: OK" if ok else "t19: РАСХОЖДЕНИЕ")
    return 0 if ok else 1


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
    base_raw = F5C.load_raw("B0", paths)[0]
    base, res = judge.staged_frames(base_raw, P, A), []
    for stage, label in acc:
        d = describe(base, frames.row_frames(fit.load_raw(stage, paths)[0], base_raw, P, A, tables.row_def(label), True, base))
        print(f"tail {stage} / {label}:", d)
        res.append({"ступень": stage, "строка": label, **d})
    pd.DataFrame(res).to_csv(Path(spec.TABLES) / "TAIL.csv", index=False, float_format=FMT)
    return 0


def run(mode: str, arg, paths) -> int:
    simple = {"--known": known, "--check-judge": C5L.judge_known, "--check-control": CN.check_control, "--check-ln": check_ln, "--check-t19": check_t19, "--t19": t19_accepted, "--tail": tail_accepted}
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
        bad = CN.guard_problems(w)
        print(f"guard: max t⁺ в парах {w.pr['tp'].max().date()}, max дата {w.pr['date'].max().date()}")
        print("guard: OK" if not bad else f"guard: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    return tables.run(mode, paths)
