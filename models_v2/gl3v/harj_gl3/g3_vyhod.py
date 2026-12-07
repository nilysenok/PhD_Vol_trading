"""HARJ-GLAVA3: сборка выходов. `assemble()` — единственный путь от рядов и движка к файлам: `out()` пишет его результат, `check()` пересобирает и сверяет с файлами, НИЧЕГО не пишет (код возврата 1 при расхождении).
Шапка каждого csv: статус, git sha (в сверке не участвует: коммит меняет sha), sha256 кода пакета и sha256 входных рядов."""
from __future__ import annotations

import subprocess

import pandas as pd

from . import g3_god2026 as G, g3_konst as K, g3_obshie as OB, g3_ohrana as O, g3_tablicy as T, g3_tekst as TX

SERIES = "K11.Jl15.Y2026_h{h}.parquet"
IGNORE = ("# git:", "git:")  # строки с git sha в сверке не участвуют


def git_sha() -> str:
    try:
        return subprocess.run(["git", "log", "-1", "--format=%h", "--abbrev=9", "--", "models_v2/gl3v"], cwd=K.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "нет"


def header(shas: dict) -> str:
    ins = "; ".join(f"{n}={v}" for n, v in shas.items())
    return f"{K.STATUS}\n# git: {git_sha()}\n# код harj_gl3 (sha256 g3_*.py): {O.code_sha()}\n# входы (sha256): {ins}\n"


def load_series() -> tuple:
    Zf = {h: pd.read_parquet(K.RYADY / f"HARJ_{K.SEL_ID}_h{h}.parquet") for h in K.HORIZONS}
    Zt = {h: pd.read_parquet(K.T2019_DIR / f"{K.SEL_ID}.T2019_h{h}.parquet") for h in K.HORIZONS}
    return Zf, Zt


def assemble(panel: pd.DataFrame = None) -> dict:
    """{'files': {имя: текст}, 'series': {h: кадр 2026}, 'ctl': контроли}: все числа считаются здесь; контрольные числа, сверка с GODA.csv и контроль якоря 2025 — обязательны (иначе исключение)."""
    p = O.read_panel() if panel is None else panel
    c = G.cell()
    Z26, chk = G.forecasts_2026(p, c)
    Zf, Zt = load_series()
    CK = OB.common_keys()
    tabs = {"T3_2": T.t32(Zf, Z26, OB.prev_version()), "T3_1_3_3_3_5": T.t135(Zt, Zf), "T3_6": T.t36(Zf, Z26), "T3_8": T.t38(Zf, CK, Z26)}
    ctl = {"контрольные_числа": T.control_numbers(Zf, Zt), "GODA": T.check_goda(tabs["T3_2"]), "якорь_2025_макс_отн": G.control_2025(p, c), "якорь_2026": chk,
           "общие_ключи": {h: len(ix) for h, ix in CK.items()}, "общие_ключи_sha": OB.keys_sha(CK), "панель_последняя_дата": str(p["date"].max().date()), "панель_строк": int(len(p))}
    head = header(O.input_shas())
    files = {f"{n}.csv": head + df.to_csv(index=False) for n, df in tabs.items()}
    files["GLAVA3.md"] = TX.glava(tabs, ctl, Z26, O.input_shas(), git_sha())
    return {"files": files, "series": {h: G.series_frame(Z26[h]) for h in K.HORIZONS}, "ctl": ctl}


def strip(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith(IGNORE))


def out(panel: pd.DataFrame = None) -> int:
    b = assemble(panel)
    K.DOCS.mkdir(parents=True, exist_ok=True)
    K.OUT.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (K.DOCS / n).write_text(t, encoding="utf-8")
    for h, d in b["series"].items():
        d.to_parquet(K.OUT / SERIES.format(h=h), index=False)
    print(f"записано: {len(b['files'])} файлов в {K.DOCS}, {len(b['series'])} рядов 2026 в {K.OUT}")
    return 0


def check(panel: pd.DataFrame = None) -> int:
    """Пересборка и сверка без записи: файлы (без строк git) и ряды 2026; код 1 при любом расхождении или отсутствии файла."""
    b = assemble(panel)
    bad = []
    for n, t in b["files"].items():
        f = K.DOCS / n
        if not f.exists() or strip(f.read_text(encoding="utf-8")) != strip(t):
            bad.append(n)
    for h, d in b["series"].items():
        f = K.OUT / SERIES.format(h=h)
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(f), d, check_exact=True)
        except (OSError, AssertionError):
            bad.append(SERIES.format(h=h))
    for n in bad:
        print(f"check: {n} не равен пересборке")
    print("check: ок" if not bad else f"check: расхождений {len(bad)}")
    return 1 if bad else 0
