"""`--gate` и `--check` для кандидата с диапазоном дня (H1-5.OBA). Порядок и условия — как у `lgbm_h1f.gate`; отличия: бары full готовит этот пакет,
записываются листья цепочки (`LISTYA.csv`), сравнение с открытой версией VOL и NaN признаков по годам, счёт возобновляется после обрыва.

Порядок `gate`: (0) кандидат без баров — отказ; (1) строка `VOROTA.csv` (последняя, «разрешено», sha кода = текущему), результата и записи об остановке нет,
отметка `--dev-equal` с тем же sha, ряд VOL на месте — всё ДО замка и ДО чтения данных; (2) замок-файл создаётся эксклюзивно (при нём — каталог `PROGRESS` с sha кода);
(3) чтение данных и баров (предикат даты при чтении); (4) сверка базы F2f full и ряда VOL ДО расчёта кандидата (сбой снимает замок и каталог); (5) расчёт по единицам
(зерно × {цепочка, TR}) с записью каждой в `PROGRESS`; (6) сверка dev-части побитно, М17 dev; (7) запись рядов, листьев, сравнения, результата, каталог `PROGRESS` удаляется.
Любое исключение после замка пишет `GATE_ABORT.txt` и оставляет замок: повтор отказан. Обрыв без исключения (kill, Ctrl-C) оставляет замок и `PROGRESS` того же sha:
следующий `--gate` с тем же кодом ПРОДОЛЖАЕТ счёт (то же детерминированное обучение, результата до конца не видно, открытие одно).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1f import devcmp, score, vorota
from models_v2.gl3v.lgbm_h1f import gate as g1f
from models_v2.gl3v.lgbm_h1f.vorota import Refusal
from models_v2.gl3v.lgbm_h1g import closure, compare, leaves, runner, spec


def _fresh(p: dict, sha: str) -> bool:
    """Ворота не открывались: ни результата, ни ряда, ни записи об остановке. Замок допустим только как след прерванного счёта этого же кода (True — продолжение)."""
    have = [str(p[k]) for k in ("res_md", "res_csv", "series", "meta", "abort") if Path(p[k]).exists()]
    if have:
        raise Refusal(f"ворота уже открывались (есть {have}); повтор — только --check")
    if not Path(p["lock"]).exists():
        return False
    mark = Path(p["progress"]) / "SHA"
    if not mark.is_file() or mark.read_text(encoding="utf-8").strip() != sha:
        raise Refusal("замок ворот уже существует (следа прерванного счёта этого кода нет)")
    return True


def gate(name: str, env, vorota_path: Path | None = None, out: Path | None = None, docs: Path | None = None, vol_out: Path | None = None,
         threads: int = 3, sha: str | None = None) -> dict:
    c = spec.cand(name)
    if not c.bars:
        raise Refusal(f"{name}: набор без баров — ворота открывает пакет lgbm_h1f; пакет lgbm_h1g — для кандидатов с диапазоном дня")
    sha, out, docs = sha or closure.code_sha(), Path(out or spec.OUT), Path(docs or spec.DOCS)
    p = spec.paths(c, out, docs, Path(vol_out or spec.VOL_OUT))
    vorota.check_row(name, sha, Path(vorota_path or spec.VOROTA))
    resume = _fresh(p, sha)
    vorota.check_mark(p, name, sha)
    if not Path(p["vol_series"]).is_file():
        raise Refusal(f"нет ряда открытой версии VOL для сравнения: {p['vol_series']}")
    out.mkdir(parents=True, exist_ok=True)
    if not resume:
        try:
            lock = open(p["lock"], "x", encoding="utf-8")
        except FileExistsError:
            raise Refusal("замок ворот уже существует")
        with lock:
            lock.write(f"ворота начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; код {sha}\n")
        Path(p["progress"]).mkdir(parents=True, exist_ok=True)
        (Path(p["progress"]) / "SHA").write_text(sha, encoding="utf-8")
    t0 = time.time()
    try:
        return _open(c, env, p, sha, threads, t0)
    except Refusal:
        raise
    except Exception as e:
        Path(p["abort"]).write_text(f"{type(e).__name__}: {e}\nзамок оставлен; ворота не открыты повторно\n", encoding="utf-8")
        raise


def _known_answers(p: dict, base: pd.DataFrame) -> pd.DataFrame:
    """База F2f full и ряд VOL своим чтением = известным ответам; иначе ValueError. Возвращает ряд VOL."""
    score.check_base(base)
    vol = pd.read_parquet(p["vol_series"])
    compare.check_vol(vol)
    return vol


def _write_extra(p: dict, c: spec.S.Cand, rows: list, cmp: dict, feat: pd.DataFrame) -> None:
    Path(p["listya"]).parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(p["feat"])
    Path(p["listya"]).write_text(leaves.to_csv(rows), encoding="utf-8")
    Path(p["nan_csv"]).write_text(compare.nan_csv(cmp), encoding="utf-8")
    Path(p["compare_csv"]).write_text(compare.to_csv(cmp), encoding="utf-8")
    Path(p["compare_md"]).write_text(compare.to_md(cmp, c.name), encoding="utf-8")


def _open(c: spec.S.Cand, env, p: dict, sha: str, threads: int, t0: float) -> dict:
    inp, F = env.inputs(c)
    base = env.base()
    try:
        vol = _known_answers(p, base)
    except ValueError as e:
        Path(p["lock"]).unlink()  # число кандидата не считалось — ворота не открыты, замок снят
        shutil.rmtree(p["progress"], ignore_errors=True)
        raise Refusal(f"сверка базы или версии VOL не сошлась, кандидат не считался: {e}")
    mine, rows = runner.run(c, inp, F, env.spec(), env.years, threads, Path(p["progress"]), sha)
    pr = inp[0]
    dd = devcmp.diff(mine, env.saved(c), devcmp.dev_keys(pr))
    if not dd["ok"] or dd["max_dln_f"] != 0.0:
        raise RuntimeError(f"dev-часть расходится с проверенными рядами: keys_equal={dd['keys_equal']}, bitwise={dd['bitwise']}")
    meta = {"candidate": c.name, "code_sha256": sha, "steps": mine["meta"], "reads": [list(r) for r in getattr(env, "reads", [])],
            "dev_diff_parts": dd["parts"]}
    geo, ssha = g1f._write_series(c, p, mine, pr, meta)
    res = score.evaluate(c, geo, base, ssha, sha, time.time() - t0)
    if abs(res["m17_dev"] - c.m17_dev) > spec.S.TOL_DEV:
        raise RuntimeError("М17 dev ряда не совпал с записанным при отборе")
    cmp = compare.build(geo, vol, base, F)
    _write_extra(p, c, rows, cmp, F.merge(geo[["date", "ticker"]], on=["date", "ticker"], how="inner"))
    Path(p["res_csv"]).parent.mkdir(parents=True, exist_ok=True)
    Path(p["res_csv"]).write_text(score.to_csv(res), encoding="utf-8")
    Path(p["res_md"]).write_text(score.to_md(res), encoding="utf-8")
    shutil.rmtree(p["progress"], ignore_errors=True)
    return res


def check(name: str, env, out: Path | None = None, docs: Path | None = None, vol_out: Path | None = None, sha: str | None = None) -> list:
    """Пересчёт результата и сравнения из записанных рядов, сверка; ничего не пишет. Возвращает список замечаний."""
    c = spec.cand(name)
    out, docs, sha = Path(out or spec.OUT), Path(docs or spec.DOCS), sha or closure.code_sha()
    p = spec.paths(c, out, docs, Path(vol_out or spec.VOL_OUT))
    bad = g1f.check(name, env, out=out, docs=docs, sha=sha)
    need = ("feat", "listya", "nan_csv", "compare_csv", "compare_md", "vol_series")
    miss = [str(p[k]) for k in need if not Path(p[k]).is_file()]
    if miss or any(b.startswith("нет файлов") for b in bad):
        return bad + ([f"нет файлов: {miss}"] if miss else [])
    series, feat, vol = pd.read_parquet(p["series"]), pd.read_parquet(p["feat"]), pd.read_parquet(p["vol_series"])
    cmp = compare.build(series, vol, env.base(), feat)
    for key, text in (("compare_csv", compare.to_csv(cmp)), ("nan_csv", compare.nan_csv(cmp)), ("compare_md", compare.to_md(cmp, c.name))):
        if Path(p[key]).read_text(encoding="utf-8") != text:
            bad.append(f"{Path(p[key]).name}: не равен пересчёту из ряда")
    n = len(Path(p["listya"]).read_text(encoding="utf-8").splitlines()) - 1
    if n != 3 * len(spec.SEEDS) * len(env.years):
        bad.append(f"LISTYA.csv: строк {n}, ожидалось {3 * len(spec.SEEDS) * len(env.years)}")
    return bad
