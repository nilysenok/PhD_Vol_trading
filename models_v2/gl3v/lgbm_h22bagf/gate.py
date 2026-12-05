"""`--gate`: единственная команда, читающая окно после 2021 и обучающая шаги full. Открывает дирижёр после строки версии в VOROTA.csv; повтор — только `--check`.

Порядок: предусловия (до чтения и записи: строка ворот + sha, нет результата / отказа, отметка dev-equal с тем же sha, dev-ряд версии, sha календаря; для BAGK1 — файл членов full) → sha256 файлов MON
и календаря по байтам → замок → чтение (предикат даты < 2026-03-02) → кадр и среда `.K` → база F3 full = 0,928004 (известный ответ) → BAG: матрица обучения full, обучение 480 моделей (шаги 2021–2025; возобновляемо),
шаг 2021 на строках dev = dev-рядам, члены → файл членов; BAGK1: члены из файла, обучений нет → слои (для BAGK1 — K1) → dev-часть = проверенному dev-ряду (≤ 1e-12) → ряд full, результат csv / md.
Сбой проверки после замка: отметка отказа, замок остаётся (ворота не повторяются без решения дирижёра); прерывание (kill, исключение) — повторный запуск возобновляет.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from models_v2.gl3v.lgbm_h22bag import store
from models_v2.gl3v.lgbm_h22bagf import closure, fullrun, members, panelwin, results, series, vorota as V, window as W
from models_v2.gl3v.lgbm_h22g import frame as Fr, gate as G, run, window as WG
from models_v2.gl3v.lgbm_h22m import frame
from models_v2.gl3v.lgbm_h22n import panel as PN


def train_members(root, paths: W.Paths, D: pd.DataFrame, sha: str, workers: int, matrix_fn, log: list) -> tuple:
    """BAG: матрица full → обучения шагов 2021–2025 (возобновляемо) → сверка шага 2021 на строках dev → члены → файл членов. Возвращает (члены, max |Δ ln f| шага 2021)."""
    matrix = (matrix_fn or panelwin.build_matrix)(root, "full", log)
    panelwin.check_window(matrix[0], "full")
    keys = members.KeysF(matrix[0], D, W.YEARS_FULL, exact=False)
    print(f"строк теста шагов 2017–2025 {sum(len(t) for t in keys.test.values())}, кадр ворот {len(D)}, строк теста вне кадра {keys.n_extra}", flush=True)
    dsha, code, worst = PN.data_sha(root), store.code_sha(), None
    for Y in W.TRAIN_YEARS:
        done, total, sec = fullrun.run(matrix, (Y,), workers, dsha, code, paths.full_dir, W.CUTS["full"])
        print(f"шаг {Y}: готово {done}/{total} моделей, {sec:.0f} с", flush=True)
        if Y == 2021:
            worst = members.check_step2021(keys, paths, dsha, code)
            print(f"шаг 2021 full на строках dev = dev-рядам: max |Δ ln f| = {worst!r}", flush=True)
    mem = members.member_dict(keys, members.build_cache(keys, "full", paths, dsha, code))
    members.write_members(paths, D, mem, sha, {"step2021_max_dln": repr(worst)})
    return mem, repr(worst)


def finish(paths: W.Paths, o: dict, mem: dict, extra: dict, t0: float) -> int:
    cand, D = paths.cand, o["e"].D
    f, fs = series.final(o, mem, cand.k1)
    ref = pd.read_parquet(paths.dev_ref)
    mx, eq = run.dev_diff(D, f, ref, same_keys=False)
    print(f"dev-часть полного прогона против проверенного dev-ряда {cand.dev_ref}: строк {len(ref)}, max |Δ ln F| = {mx!r}, побитно: {'да' if eq else 'нет'}", flush=True)
    if not mx <= W.DEV_TOL:
        raise SystemExit(f"отказ: dev-часть полного прогона не равна проверенному dev-ряду (max |Δ ln F| = {mx!r}) — результат не записан; замок оставлен")
    kref = series.k_refs(o, cand.k1)
    sha = results.write_series(paths, D, f, fs, o["tcal"], o["tp"], o["g2"])
    res = results.collect(cand, D, f, fs, run.dev_rows(D, ref), {**extra, "k_by_year": results.dumps(kref), "seconds": round(time.time() - t0, 1)}, sha, o["tcal"], o["tp"], o["g2"])
    results.write(paths, res)
    print(results.line(res))
    print("по годам 2017–2025:", *(f"{y}: {v:.6f}" for y, v in json.loads(res["m17_by_year"]).items()))
    print("по зёрнам:", *(f"{s}: {v:.6f}" for s, v in json.loads(res["m17_by_seed"]).items()))
    for n, v in kref.items():
        print(f"справочно {n} (тем же конвейером):", *(f"{y}: {x:.6f}" for y, x in v.items()))
    return 0


def run_gate(root, paths: W.Paths, sha: str, cal_sha: str, t0: float, workers: int, matrix_fn) -> int:
    cand, log = paths.cand, []
    o = series.world(root, "full", cand, paths.cal_file, log)
    D = o["e"].D
    base = G.check_base(D)
    print(f"известный ответ: база F3 full {base:.6f} (известное {WG.BASE_M17_FULL}); строк {len(D)}; чтений {len(log)}", flush=True)
    if members.members_problem(paths, sha) is None:
        mem, worst = members.read_members(paths, D, sha), json.loads(paths.members_meta.read_text())["step2021_max_dln"]
        print("члены full: готовый файл членов (обучений нет)", flush=True)
    else:
        mem, worst = train_members(root, paths, D, sha, workers, matrix_fn, log)
    msha = json.loads(paths.members_meta.read_text())["sha256"]
    extra = {"base_m17_full": repr(base), "members_sha256": msha, "mon_sha256": ";".join(f"{s}:{WG.MON_FULL_SHA[s]}" for s in sorted(WG.MON_FULL_SHA)), "calendar_sha256": cal_sha,
             "code_sha256": sha, "models": W.N_MODELS, "step2021_max_dln": worst}
    return finish(paths, o, mem, extra, t0)


def main(root, paths: W.Paths, workers: int = 6, matrix_fn=None) -> int:
    sha = closure.code_sha()
    if (bad := V.preconditions(paths, sha)):
        print("отказ --gate (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    Fr.check_mon_sha(root, WG.FULL)  # по байтам; несовпадение — отказ без замка и без чтения строк
    t0, cal_sha = time.time(), frame.check_cal_sha(paths.cal_file)
    print("замок поставлен" if V.start_lock(paths, sha) else "возобновление прерванного запуска (замок уже был)", flush=True)
    try:
        return run_gate(root, paths, sha, cal_sha, t0, workers, matrix_fn)
    except SystemExit as e:
        V.mark_failed(paths, str(e.code))
        raise
