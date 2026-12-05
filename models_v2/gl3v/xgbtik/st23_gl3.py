"""Материалы главы 3 по версии XGBoost по тикерам (лист Л10, круг 7): годы, тикеры, ряды для гибрида.

  python3 -m models_v2.gl3v.xgbtik.st23_gl3 --write          (расчёт, самопроверка, запись в docs/plany/xgb/tik/gl3/ и data/regen/gl3v/XGBTIK/ryady_gl3/)
  python3 -m models_v2.gl3v.xgbtik.st23_gl3 --check          (то же без записи: сверка с файлами; расхождение — код 1)
  python3 -m models_v2.gl3v.xgbtik.st23_gl3 --check-otchet   (отношения и p на full в SRAVNENIE.csv против krug_7/OTCHET_KRUG_7.md)

Версия — `sravn_data.version` (h1 — svodka/VYBOR.csv, картина А; h5, h22 — krug_7/VYBOR.csv; в коде не зашита), ряды — `sravn_data.load_xgb` / `load_harj`.
Новых пар на full не открывается: читаются только уже открытые пары (`sravn_data.check_opened`). Строк с датой цели после 31.12.2025 в рядах нет.
"""
from __future__ import annotations

import argparse
import hashlib
import sys

import pandas as pd

from . import sravn_core as C, sravn_data as D, sravn_md as T, st23_tables as S
from .consts import DIR, DOC, HORIZONS

OUT = DOC / "gl3"
RYADY = DIR / "ryady_gl3"
TOL_FILE = 1e-9  # М17 по файлу против М17 окна сравнения
TOL_VYBOR = 5.1e-5  # 4 знака в VYBOR.csv
OTCHET = DOC / "krug_7/OTCHET_KRUG_7.md"
SRAVN_CSV = DOC / "sravn_harj/SRAVNENIE.csv"


def file_name(h: int, part: str) -> str:
    return f"xgb_tik_h{h}_{part}.parquet"


def build(log=print) -> dict:
    """{'frames': {имя файла: кадр}, 'texts': {имя: текст}, 'info': строки RYADY}; отказ (Refusal) — ничего не записано."""
    frames, res, Ms, info = {}, {}, {}, []
    for h in HORIZONS:
        x, hj = D.load_xgb(h), D.load_harj(h)
        M = C.merge_pair(x, hj)
        Ms[h], res[h] = M, C.compare(x, hj, h)
        vr = D.version_row(h)
        for part, year, win, key in (("full", None, "full", "M17_full"), ("test2019", 2019, "2019", "M17_2019")):
            df = S.ryad(x, h, year)
            m_file, m_win, m_v = S.m17_file(df), res[h]["windows"][win]["m17_x"], float(vr[key].replace(",", "."))
            if abs(m_file - m_win) > TOL_FILE or abs(m_file - m_v) > TOL_VYBOR:
                raise C.Refusal(f"h{h} {part}: М17 по файлу {m_file:.10f}, окно сравнения {m_win:.10f}, VYBOR {m_v}")
            if df["tdate"].max() > C.CUT_FULL or df["date"].dt.year.min() < C.YEARS[0] or (year and not (df["date"].dt.year == year).all()):
                raise C.Refusal(f"h{h} {part}: строки вне окна")
            frames[file_name(h, part)] = df
            info.append({"h": h, "part": part, "version": f"{vr['stupen']} · {vr['forma']}", "n": len(df), "m17": m_file, "m17_win": m_win, "m17_vybor": m_v,
                         "n_rv0": int((df["rv"] <= 0).sum()), "d0": df["date"].min(), "d1": df["date"].max(), "t1": df["tdate"].max()})
            log(f"h{h} {part}: строк {len(df)}, М17 {m_file:.6f}")
    return {"frames": frames, "info": info, "res": res, "Ms": Ms}


def sha_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ryady_md(info: list, sha: dict) -> str:
    rows = [[f"`data/regen/gl3v/XGBTIK/ryady_gl3/{file_name(i['h'], i['part'])}`", f"`{sha[file_name(i['h'], i['part'])]}`", i["n"], i["version"], T.f(i["m17"], 10),
             T.f(i["m17_win"], 10), T.f(i["m17_vybor"], 4), i["n_rv0"], f"{i['d0']:%d.%m.%Y}–{i['d1']:%d.%m.%Y}", f"{i['t1']:%d.%m.%Y}"] for i in info]
    t = T.md_table(["файл", "sha256", "строк", "версия (ступень · форма)", "М17 по файлу", "М17 окна сравнения", "М17 VYBOR", "строк rv ≤ 0", "даты прогноза", "последняя цель"], rows)
    return ("# Ряды XGBoost по тикерам для линии гибрида (круг 7, лист Л10)\n\n"
            "Статус: разработка и тест 2019–2025 по правилу круга 7; числа full и 2019 — потолок (выбор по dev среди открытых пар, поправка на число попыток не применена). "
            "Данные после 31.12.2025 не читались и в файлах нет.\n\n"
            "Версии читаются из `svodka/VYBOR.csv` (h1, картина А) и `krug_7/VYBOR.csv` (h5, h22) при построении (`st23_gl3`); пары открыты на full и 2019 в `POPYTKI.csv`, новых не открывалось.\n\n"
            "Столбцы: `ticker`, `date` — дата прогноза, `tdate` — дата цели, `h`, `rv` — реализованная RV цели, `f` — прогноз версии в её форме (QLIKE = r − ln r − 1, r = rv/f). "
            "Порядок строк — (ticker, date).\n\n"
            "Окно full (строгое): дата прогноза 2017–2025 и дата цели не позже 31.12.2025. Файл `_test2019` — строки full с годом даты прогноза 2019. "
            "М17 = среднее по 17 бумагам среднего QLIKE бумаги (строки с rv ≤ 0 в QLIKE не входят, но остаются в файле как есть — столбец «строк rv ≤ 0»). "
            "М17 окна сравнения — `sravn_core`, общие строки с HAR-J K11.Jl15; расхождение с М17 по файлу не больше 1e-9, с VYBOR — не больше 5,1e-5 (4 знака).\n\n" + t + "\n")


def texts(b: dict, sha: dict) -> dict:
    tk = S.ticker_rows(b["Ms"])
    pre = "Статус: разработка и тест 2019–2025, версия круга 7; числа full и 2019 — потолок. Окна: full — дата прогноза 2017–2025, цель ≤ 31.12.2025; 2019 — год даты прогноза; dev — цель ≤ 31.12.2021. HAR-J K11.Jl15 на общих строках.\n\n"
    return {"PO_GODAM.csv": S.year_table(b["res"], False), "TIKERY.csv": S.ticker_table(tk, False),
            "PO_GODAM.md": "# М17 QLIKE по годам, XGBoost по тикерам и HAR-J\n\n" + pre + "Год — по дате прогноза; итог — окно full целиком.\n\n" + S.year_table(b["res"], True) + "\n",
            "TIKERY.md": "# QLIKE по тикерам: XGBoost (full, 2019, dev) и HAR-J full\n\n" + pre + "Строка М17 — среднее по 17 бумагам.\n\n" + S.ticker_table(tk, True) + "\n",
            "RYADY.md": ryady_md(b["info"], sha)}


def disk_sha(b: dict) -> dict:
    return {n: sha_of(RYADY / n) if (RYADY / n).exists() else "" for n in b["frames"]}


def write(b: dict) -> None:
    RYADY.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, df in b["frames"].items():
        df.to_parquet(RYADY / n, index=False)
    for n, t in texts(b, disk_sha(b)).items():
        (OUT / n).write_text(t, encoding="utf-8")


def check(b: dict) -> list:
    """Расхождения с файлами: ряды (кадр целиком), тексты (побайтно, sha256 берётся с диска)."""
    bad = []
    for n, df in b["frames"].items():
        p = RYADY / n
        if not p.exists() or not pd.read_parquet(p).equals(df):
            bad.append(n)
    sha = disk_sha(b)
    bad += [n for n, t in texts(b, sha).items() if not (OUT / n).exists() or (OUT / n).read_text(encoding="utf-8") != t]
    return bad


def check_otchet() -> list:
    """Строки h5 и h22 первой таблицы OTCHET_KRUG_7.md против SRAVNENIE.csv (окно full): М17 до 4 знаков, p побайтно, разница в % — в пределах 0,02 (HAR-J в правиле круга округлён)."""
    got = {}
    for ln in OTCHET.read_text(encoding="utf-8").splitlines():
        c = [s.strip() for s in ln.strip("|").split("|")]
        if len(c) == 5 and c[0] in ("5", "22"):
            got[int(c[0])] = c
    out = []
    rows = {(int(r.split(";")[1])): r.split(";") for r in SRAVN_CSV.read_text(encoding="utf-8").splitlines()[1:] if r.split(";")[2] == "full"}
    for h in (5, 22):
        r, c = rows[h], got[h]
        num = lambda s: float(s.replace(",", "."))  # noqa: E731
        ok = abs(num(r[5]) - num(c[1])) < 5.1e-5 and abs(num(r[6]) - num(c[2])) < 5.1e-5 and abs(num(r[9]) - num(c[3])) <= 0.02 + 1e-9 and r[12] == c[4]
        out.append((h, ok, f"XGBoost {r[5]} / {c[1]}, HAR-J {r[6]} / {c[2]}, разница % {r[9]} / {c[3]}, p {r[12]} / {c[4]}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for a in ("--write", "--check", "--check-otchet"):
        g.add_argument(a, action="store_true")
    a = ap.parse_args(argv)
    if a.check_otchet:
        res = check_otchet()
        for h, ok, s in res:
            print(("совпало " if ok else "РАСХОЖДЕНИЕ ") + f"h{h}: " + s + "  (SRAVNENIE.csv / OTCHET_KRUG_7.md)")
        return 0 if all(ok for _, ok, _ in res) else 1
    try:
        b = build()
    except C.Refusal as e:
        print(f"ОТКАЗ: {e}")
        return 2
    if a.write:
        write(b)
        print(f"записано: {len(b['frames'])} рядов, {len(texts(b, disk_sha(b)))} текстов")
        return 0
    bad = check(b)
    print("сверка: файлы совпали" if not bad else f"сверка: расходятся {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
