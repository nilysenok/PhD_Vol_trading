"""Кэш сырых ln-прогнозов шагов по (вид, член, год, зерно, b): ключ (Д5) = хэш кода, входов (панель, параметры, sha файла опоры) и полной конфигурации; запись атомарна;
готовый файл не перезаписывается; работа делится между процессами (процесс k из n берёт задания с номером ≡ k mod n); возобновление — готовые пропускаются.
Файл: `<вид>.<член>.y<год>.s<зерно>.b<NN>.<ключ12>.npy` + `.json` (мета). Смена кода, входов, опоры или конфигурации — промах кэша.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as D
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22t import reglam
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import fit as F, spec as S, sup as SU
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit as f7

HERE = Path(__file__).resolve().parent


def code_sha() -> str:
    h = hashlib.sha256()
    for p in (HERE / "fit.py", HERE / "sup.py", HERE / "spec.py", Path(D.__file__), Path(P.__file__), Path(reglam.__file__), Path(panel.__file__), Path(eng.__file__), Path(core.__file__),
              Path(f3.__file__), Path(f7.__file__), Path(data.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def key_of(vid: str, member: str, Y: int, seed: int, b: int, dsha: str, code: str, opora_sha: str) -> str:
    spec = f3.noes_spec()
    cfg = {"vid": vid, "member": member, "year": Y, "seed": seed, "b": b, "frac": D.FRAC, "gen": D.gen_seed(b, seed), "mono": member == "MON", "form": "subtract", "p_cols": list(S.P_COLS),
           "params": reglam.base_params(spec, seed, Y, spec["ntrees"][0]), "opora": None if vid == S.BASE else opora_sha}
    return hashlib.sha256(f"{json.dumps(cfg, sort_keys=True, default=str)}|{code}|{dsha}".encode()).hexdigest()


def path_of(vid: str, member: str, Y: int, seed: int, b: int, key: str, ext: str, out: Path = S.RAW) -> Path:
    return Path(out) / f"{vid}.{member}.y{Y}.s{seed}.b{b:02d}.{key[:12]}.{ext}"


def have(vid, member, Y, seed, b, key, out: Path = S.RAW) -> bool:
    return path_of(vid, member, Y, seed, b, key, "npy", out).exists() and path_of(vid, member, Y, seed, b, key, "json", out).exists()


def save(res: dict, key: str, dsha: str, code: str, out: Path = S.RAW) -> None:
    m = res["meta"]
    a, j = (path_of(m["vid"], m["member"], m["year"], m["seed"], m["b"], key, e, out) for e in ("npy", "json"))
    if a.exists() or j.exists():
        raise FileExistsError(f"ряд уже записан, перезапись отказана: {a.name}")
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = a.with_name(a.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, res["raw"])
    os.replace(tmp, a)
    j.write_text(json.dumps({**m, "key": key, "code_sha": code, "data_sha": dsha}, indent=1, ensure_ascii=False))


def jobs(vids, bs, years=S.YEARS, seeds=S.SEEDS) -> list:
    """Детерминированный список заданий (вид, год, зерно, b, член): сначала b = 0 всех видов, затем возмущённые наборы."""
    return [(v, Y, s, b, m) for b in bs for v in vids for Y in years for s in seeds for m in S.MEMBERS]


def load_raw(vid, member, Y, seed, b, dsha, code, opora_sha, out: Path = S.RAW) -> np.ndarray:
    key = key_of(vid, member, Y, seed, b, dsha, code, opora_sha)
    if not have(vid, member, Y, seed, b, key, out):
        raise SystemExit(f"отказ: нет ряда {vid} {member} y{Y} s{seed} b{b} с текущим ключом — обучить командой --fit")
    return np.load(path_of(vid, member, Y, seed, b, key, "npy", out))


def run(root, vids, bs, worker: int, workers: int, matrix=None, sup=None, out: Path = S.RAW, opora: Path = S.OPORA) -> tuple:
    """Обучает недостающие задания процесса; (готово, всего своих). `matrix` — (pr, X, y, cols) и `sup` (тесты); без них — панель dev и файл опоры."""
    pr, X, y, cols = matrix or panel.build_matrix(root)
    sup = sup or (SU.load(pr, opora) if any(v != S.BASE for v in vids) else None)
    dsha, code, osha = panel.data_sha(root) if matrix is None else "synthetic", code_sha(), file_sha(opora) if Path(opora).exists() else "synthetic"
    mine, done = [j for i, j in enumerate(jobs(vids, bs)) if i % workers == worker], 0
    for vid, Y, seed, b, member in mine:
        key = key_of(vid, member, Y, seed, b, dsha, code, osha)
        if not have(vid, member, Y, seed, b, key, out):
            t0 = time.time()
            save(F.fit_step(member, vid, pr, X, y, cols, Y, seed, sup, b), key, dsha, code, out)
            print(f"{vid} {member} y{Y} s{seed} b{b:02d} готов за {time.time() - t0:.0f} с", flush=True)
        done += 1
    return done, len(mine)


def status(root, vids, bs, out: Path = S.RAW, opora: Path = S.OPORA) -> dict:
    """{вид: (готово, нужно)} по текущему ключу."""
    dsha, code, osha = panel.data_sha(root), code_sha(), file_sha(opora)
    return {v: (sum(have(v, m, Y, s, b, key_of(v, m, Y, s, b, dsha, code, osha), out) for (_, Y, s, b, m) in jobs([v], bs)), len(jobs([v], bs))) for v in vids}
