"""Одноразовые команды `--full` и `--t19`: слой S на ГОТОВОМ ряде базы (обучений нет). Формы: PS (база P — ряд ворот пакета круга 2) и DS (база D — сохранённый ряд ворот действующей версии).

Порядок: (1) последняя строка кандидата `H<h>-NHS.<форма>.<режим>` в VOROTA.csv — «разрешено», sha замыкания равен текущему; результата, замка и записи об отказе нет; входной ряд есть — всё ДО замка и ДО чтения;
(2) замок O_EXCL; (3) чтение входного ряда и опоры (предел дат 2026-02-03); (4) слой; (5) full: dev-часть равна dev-расчёту формы (1e-12); (6) запись ряда и результата.
Сбой после замка пишет `GATE_ABORT` и оставляет замок. Тест 2019: вход — ряд базы со строками 2018 (пул слоя: пары t⁺ ≤ 31.12.2018) и 2019 годов, вес 2019 года — замороженный на D_STAR.
Ряды ворот под охраной sha — только чтение. В листе на настоящих данных не запускалась (проверка на синтетике).
"""
from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5a import score
from models_v2.gl3v.lgbm_nhs import forms, source, spec
from models_v2.gl3v.lgbm_nhs.source import Refusal

ALLOWED = "разрешено"
HERE = Path(__file__).resolve().parent
GOAL_FULL = {1: 0.370, 5: 0.800, 22: 0.850}
GOAL_T19 = {1: 0.284, 5: 0.372, 22: 0.445}
D_FULL = {1: "h1g/H1-5.OBA.full.s0.parquet", 5: "h5a/H5-7.SREZ.full.h5.parquet", 22: "h22m/H22-11.ENS.K.full.h22.parquet"}  # ряды ворот действующих версий (VERSII.csv)
D_FULL_K1 = "h22m/H22-18.ENSK1.K.full.h22.parquet"  # поправка K1 (столбец g2)


def code_sha() -> str:
    h = hashlib.sha256()
    root = spec.REPO / "models_v2/gl3v"
    for p in sorted(HERE.glob("*.py")) + [root / "lgbm_h22a/layers.py", root / "lgbm_h5a/layer.py", root / "lgbm_t19/calib.py", root / "lgbm_h22k/layer.py"]:
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def paths(h: int, form: str, mode: str, out: Path = spec.OUT, doc: Path = spec.DOC) -> dict:
    n = spec.gate_name(h, form, mode)
    return {"name": n, "lock": out / f"GATE_STARTED.{n}.lock", "abort": out / f"{n}.GATE_ABORT.txt", "series": out / f"{n}.series.parquet",
            "res_csv": doc / f"VOROTA_{n}.csv", "res_md": doc / f"VOROTA_{n}.md", "dev": out / f"DEV_{form}_h{h}.parquet"}


def last_row(path: Path, name: str) -> dict | None:
    if not Path(path).is_file():
        return None
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or any(c not in rd.fieldnames for c in ("candidate", "status", "code_sha256")):
            return None
        rows = [r for r in rd if (r.get("candidate") or "").strip() == name]
    return rows[-1] if rows else None


def preconditions(h: int, form: str, mode: str, p: dict, sha: str, vorota, inp: Path) -> None:
    if form not in ("PS", "DS"):
        raise Refusal("ворота слоя: форма PS или DS (форма P — ворота пакета круга 2)")
    r = last_row(vorota, p["name"])
    if r is None or r.get("status") != ALLOWED:
        raise Refusal(f"нет строки «{ALLOWED}» для {p['name']} в {vorota}")
    if r.get("code_sha256") != sha:
        raise Refusal(f"sha кода в строке {r.get('code_sha256')} ≠ текущий {sha}")
    have = [str(p[k]) for k in ("lock", "abort", "series", "res_csv", "res_md") if Path(p[k]).exists()]
    if have:
        raise Refusal(f"ворота уже открывались (есть {have}); повтор отказан")
    if not Path(inp).is_file() and not (mode == "full" and form == "DS" and h == 22):
        raise Refusal(f"нет входного ряда базы {inp}")


def lock(p: dict, sha: str) -> None:
    p["lock"].parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(p["lock"], "x", encoding="utf-8")
    except FileExistsError:
        raise Refusal("замок ворот уже существует")
    with f:
        f.write(f"ворота начаты {time.strftime('%Y-%m-%d %H:%M:%S')}; код {sha}\n")


def base_full(h: int, form: str, inp: Path, reg: Path = spec.REG) -> source.Base:
    """Ряд ворот базы → Base (кадры: date, ticker, rv, tp, F, f). h5 — кадры зёрен `G_s*`; h22 — `ENS` и K1 (`g2`)."""
    op = source.read_opora(h, spec.LIMIT)
    S = pd.read_parquet(inp)
    if h == 5:
        return source.Base(h, [source.attach(source._frame(S, f"G_s{s}"), op, False) for s in spec.SEEDS], label=form)
    if h == 1:
        return source.Base(h, [source.attach(source._frame(S, "f"), op, False)], label=form)
    if form == "PS":
        g2 = S["f_k1"].to_numpy(float) - S["f"].to_numpy(float)
        g2 = np.where(g2 > 0, g2, 0.0)
        return source.Base(h, [source.attach(source._frame(S, "f"), op, True)], g2=g2, label=form)
    K = pd.read_parquet(reg / D_FULL_K1)
    S = S.assign(tp=S["tpan"]).merge(K[["date", "ticker", "g2"]], on=source.KEYS, how="left", validate="one_to_one")
    return source.Base(h, [source.attach(source._frame(S, "f"), op, True)], g2=S["g2"].to_numpy(float), label=form)


def base_t19(h: int, form: str, inp: Path) -> source.Base:
    """Вход теста 2019: date, ticker, rv, tp, F (+ seed у h5, + g2 у h22), строки 2018 и 2019 годов."""
    S = pd.read_parquet(inp)
    if not ((S["date"].dt.year == 2018).any() and (S["date"].dt.year == 2019).any()):
        raise Refusal("во входном ряде теста 2019 нет строк 2018 или 2019 года")
    if (S["date"] > pd.Timestamp("2019-12-30")).any() or (S["tp"] > pd.Timestamp("2020-02-10")).any():
        raise Refusal("во входном ряде есть строки позже границы теста 2019")
    op = source.read_opora(h, pd.Timestamp("2019-12-30"), spec.OPORA / f"OPORA_T2019_h{h}.parquet")
    parts = [S[S["seed"] == s] for s in spec.SEEDS] if "seed" in S else [S]
    fr = [source.attach(x[["date", "ticker", "rv", "tp", "F"]].reset_index(drop=True), op, True) for x in parts]
    g2 = None if "g2" not in S else parts[0]["g2"].to_numpy(float)
    return source.Base(h, fr, g2=g2, label=form)


def evaluate(base: source.Base, mode: str) -> dict:
    """{'frames', 'w_mean', 'm17', 'L', 'k1': (кадры, М17) у h22}. full: чтение А (год даты прогноза, 2017–2025); тест 2019: вес замороженный, оценка строк 2019 года."""
    frames, ws = forms.slay(base, frozen=(mode == "t19"))
    keep = (lambda f: f[f["date"].dt.year == 2019]) if mode == "t19" else (lambda f: f)
    L = score.table([keep(f) for f in frames], "F")
    out = {"frames": frames, "w_mean": float(np.mean([np.mean(w) for w in ws])), "m17": score.m17_of(L), "L": L, "k1": None}
    if base.g2 is not None:
        fk = forms.with_k1(frames, base.g2)
        out["k1"] = (fk, score.m17_of(score.table([keep(f) for f in fk], "F")))
    return out


def run(h: int, form: str, mode: str, inp: Path | None = None, vorota: Path | None = None, out: Path = spec.OUT, doc: Path = spec.DOC, sha: str | None = None, dev_ref=None) -> dict:
    sha = sha or code_sha()
    p = paths(h, form, mode, out, doc)
    inp = Path(inp or default_input(h, form, mode))
    preconditions(h, form, mode, p, sha, vorota or spec.VOROTA, inp)
    lock(p, sha)
    try:
        return _run(h, form, mode, p, inp, sha, dev_ref)
    except Refusal:
        raise
    except Exception as e:
        p["abort"].write_text(f"{type(e).__name__}: {e}\nзамок оставлен; ворота не открыты повторно\n", encoding="utf-8")
        raise


def _run(h: int, form: str, mode: str, p: dict, inp: Path, sha: str, dev_ref) -> dict:
    base = base_full(h, form, inp) if mode == "full" else base_t19(h, form, inp)
    ev = evaluate(base, mode)
    if mode == "full" and dev_ref is not None:
        dev_check(ev["frames"], dev_ref(h, form))
    goal = (GOAL_FULL if mode == "full" else GOAL_T19)[h]
    res = {"candidate": p["name"], "m17": ev["m17"], "m17_k1": float("nan") if ev["k1"] is None else ev["k1"][1], "goal": goal, "passed": "да" if ev["m17"] <= goal else "нет",
           "w_mean": ev["w_mean"], "n": int(len(ev["L"])), "code_sha256": sha}
    ser = [f.assign(seed_i=i, k1=False) for i, f in enumerate(ev["frames"])] + ([] if ev["k1"] is None else [f.assign(seed_i=i, k1=True) for i, f in enumerate(ev["k1"][0])])
    p["series"].parent.mkdir(parents=True, exist_ok=True)
    pd.concat(ser, ignore_index=True).to_parquet(p["series"], index=False)
    p["res_csv"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([res]).to_csv(p["res_csv"], index=False)
    k1 = "" if ev["k1"] is None else f"; с сигналом {ev['k1'][1]:.6f}"
    p["res_md"].write_text(f"# {p['name']}: М17 {ev['m17']:.6f}{k1} (цель ≤ {goal}); средний вес {ev['w_mean']:.4f}; строк {res['n']}; ворота {'пройдены' if res['passed'] == 'да' else 'не пройдены'}\n", encoding="utf-8")
    return res


def dev_check(frames: list, dev_frames: list, tol: float = 1e-12) -> None:
    """Dev-часть ряда ворот (даты и цели ≤ 31.12.2021) равна dev-расчёту формы: вес даты не зависит от строк после неё."""
    for a, b in zip(frames, dev_frames):
        m = a[a["tp"] <= spec.CUT_DEV].merge(b[["date", "ticker", "F"]], on=source.KEYS, suffixes=("", "_dev"), validate="one_to_one")
        if len(m) != len(b) or np.max(np.abs(np.log(m["F"]) - np.log(m["F_dev"]))) > tol:
            raise RuntimeError("dev-часть ряда ворот расходится с dev-расчётом формы")


def default_input(h: int, form: str, mode: str) -> Path:
    """Входной ряд базы. DS full — ряд ворот действующей версии (VERSII.csv); PS full — ряд ворот пакета круга 2; тест 2019 — готовит дирижёр: `T19_BAZA_<форма>_h<h>.parquet`."""
    if mode == "t19":
        return spec.OUT / f"T19_BAZA_{form}_h{h}.parquet"
    if form == "DS":
        return spec.REG / D_FULL[h]
    if h == 1:
        from models_v2.gl3v.lgbm_nh1 import spec as s1
        return s1.paths("P", s1.OUT, s1.DOCS)["series"]
    return spec.REG / ("nh/h5/FULL_P.parquet" if h == 5 else "nh/h22/H22-NH.P.full.series.parquet")


def full(h: int, form: str, **kw) -> dict:
    return run(h, form, "full", dev_ref=kw.pop("dev_ref", dev_ref_real), **kw)


def t19(h: int, form: str, **kw) -> dict:
    return run(h, form, "t19", **kw)


def dev_ref_real(h: int, form: str) -> list:
    """Dev-расчёт формы (без K1) для сверки dev-части ряда ворот."""
    return forms.variants(h, source.build_ctx() if h == 22 else None)[str(h)][form][0]
