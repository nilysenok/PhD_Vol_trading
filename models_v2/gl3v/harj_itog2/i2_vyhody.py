"""HARJ-ITOG2: сборка всех выходов. `build()` — единственный путь от движка к файлам: `out()` пишет его результат (таблицы, `ITOG.md`, `KONTROL.json`, ряды `ryady/`, ряды теста 2019), `check()` сверяет файлы с пересборкой
и НИЧЕГО не пишет. Контроль воспроизведения (`POD/K11`, 1e-12) не пройден — `out()` отказывает без записи."""
from __future__ import annotations

import json

import pandas as pd

from . import i2_chtenie as C, i2_dannye as Dn, i2_filtr as F, i2_g26 as G26, i2_metr as M, i2_period as P, i2_period2 as P2, i2_poteri as PT, i2_poteri_tekst as PX, i2_ryady as X, i2_ryady26 as R26, i2_spec as S, i2_sravn as R, i2_sravn_dann as Sd, i2_tabl as T, i2_tekst2 as TX, i2_ustojch as U


SHOWN26 = "docs/plany/harj/ITOG2/ryady_2026"  # путь каталога рядов 2026 в примере README


def csv(df: pd.DataFrame) -> str:
    return S.STATUS + "\n" + df.to_csv(index=False)


def period_tables(Z: dict, Z26: dict, V: dict = None, V26: dict = None) -> dict:
    """Таблицы двух периодов рядом (`PERIOD_*.csv`; `i2_period`, `i2_period2`): шесть чисел, D и планки, по бумагам, по годам и янв–фев 2026, фильтр и доли замен, устойчивость; сравнение версий — если заданы `V`, `V26`."""
    Zf, Zt = ({h: Z[(k, h)] for h in S.HORIZONS} for k in ("full", "test"))
    Zd = {h: Z[("dev", h)] for h in S.HORIZONS} if ("dev", S.HORIZONS[0]) in Z else None
    out = {"PERIOD_CHISLA.csv": P.chisla_table(Zf, Zt, Z26), "PERIOD_D.csv": P.d_table(Zf, Zt, Z26), "PERIOD_BUMAGI.csv": P.tickers_table(Zf, Z26, Zd), "PERIOD_GODA.csv": P.years_table(Zf, Z26),
           "PERIOD_FILTR.csv": P.filter_table(Zf, Z26), "PERIOD_USTOJCH.csv": P2.ustojch_table(Zf, Zt, Z26)}
    if V is not None:
        out["PERIOD_SRAVNENIE.csv"] = P2.sravnenie_table(V, Z, Z26, V26 or {})
    return out


def tables(Z: dict, lam: float, V: dict, Z26: dict, V26: dict) -> dict:
    """Таблицы итога; `V` — ряды строк сравнения (`i2_sravn_dann.load_all`); `Z26`, `V26` — якорь 2026 базовой и версий-клеток."""
    Zf, Zd, Zt = ({h: Z[(k, h)] for h in S.HORIZONS} for k in ("full", "dev", "test"))
    Fp, Tp = U.point(*U.frames(Z, S.FILTERS[0]))
    ex = [U.exclusions(*U.frames(Z, flt), flt) for flt in S.FILTERS]
    return {"USTOJCH_SRAVNENIE.csv": R.table(V, Z), **{"SVOD.csv": T.svod(Fp, Tp), "TIKERY.csv": T.tikery(Zf, Zd), "GODA.csv": T.goda(Zf), "T2019.csv": T.t2019(Zt, Zf), "FILTR_M17.csv": F.m17_table(Z, lam),
            "FILTR_ZAMENY.csv": F.zameny_table(Z), "FILTR_GODA.csv": F.goda_table(Z, lam), "FILTR_DOLI.csv": F.doli_table(Z, lam), "CHTENIE.csv": C.table(Z), "USTOJCH_GOD.csv": pd.concat([e[0] for e in ex], ignore_index=True),
            "USTOJCH_BUMAGA.csv": pd.concat([e[1] for e in ex], ignore_index=True), "USTOJCH_BOOT.csv": U.boot_table(Z)}, **period_tables(Z, Z26, V, V26)}


def build(panels=None, ext_panel=None) -> dict:
    """{'files': {имя: текст}, 'Z': кадры рядов, 'kontrol': контроль, 'c': клетка}; `panels` — (full, dev) панели (тесты подменяют); `ext_panel` — основная панель до 03.02.2026 (якорь 2026; по умолчанию читается с охраной дат)."""
    c = S.cell()
    pf, pdv = panels or Dn.panels()
    Z = Dn.recompute(c, pf, pdv)
    kontrol = Dn.control(Z)
    V = Sd.load_all(pf)
    kontrol["сравнение"] = {k: v["ctl"] for k, v in V.items()}
    kontrol["ok"] = bool(kontrol["ok"] and all(v["ctl"]["ok"] for v in V.values()))
    if ext_panel is None:
        from models_v2.gl3v.harj_gl3 import g3_ohrana as O  # noqa: PLC0415 — `harj_gl3` сам импортирует `harj_itog2`

        ext_panel = O.read_panel()
    Z26 = G26.engine(c, ext_panel)
    kontrol["якорь_2026"] = G26.control(Z26, S.ROOT / "data/regen/gl3v/HARJ/GLAVA3")
    kontrol["ok"] = bool(kontrol["ok"] and all(v["ok"] for v in kontrol["якорь_2026"].values()))
    tabs = tables(Z, c.lam, V, Z26, P2.versions_2026(V, ext_panel))
    files = {n: csv(df) for n, df in tabs.items()}
    files["KONTROL.json"] = json.dumps(kontrol, ensure_ascii=False, indent=1, default=str)
    files["ITOG.md"] = TX.itog(tabs, kontrol, c, Z)
    return {"files": files, "Z": Z, "Z26": Z26, "kontrol": kontrol, "c": c}


def out() -> int:
    b = build()
    if not b["kontrol"]["ok"]:
        print("контроль воспроизведения не пройден (POD/K11, 1e-12): запись отменена")
        return 1
    S.DOCS.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (S.DOCS / n).write_text(t, encoding="utf-8")
    Zf = {h: b["Z"][("full", h)] for h in S.HORIZONS}
    Zt = {h: b["Z"][("test", h)] for h in S.HORIZONS}
    if not (S.RYADY / "README.md").exists():  # выданные потребителям ряды full не перезаписываются; расхождение с пересборкой ловит `check`
        X.write(Zf)
    X.write_t(Zt)  # ряды отдельного прогона теста 2019 — дополнение к выданным full; README переписывается (sha всех файлов с диска)
    PT.write(Zf, Zt)  # дневные потери QLIKE (блок 8, п. 5): двенадцать файлов рядом с рядами
    shas26 = R26.write(b["Z26"], S.DOCS / R26.DIR, S.SEL_ID)  # ряды января–февраля 2026 в git: отдельный каталог (в `ryady/` тесты фиксируют 24 файла)
    (S.DOCS / R26.DIR / "README.md").write_text(R26.readme(S.SEL_ID, b["Z26"], shas26, SHOWN26), encoding="utf-8")
    (S.RYADY / "README.md").write_text(_readme(b), encoding="utf-8")
    S.OUT.mkdir(parents=True, exist_ok=True)
    for h in S.HORIZONS:
        Zt[h].to_parquet(S.test_out(h), index=False)
    return 0


def check(builder=build) -> int:
    """Только чтение: файлы = пересборка; ряды на диске = ряды движка (значения) = ряды `POD/K11` (1e-12); sha в README = sha файлов; М17 из csv = доложенному; ряды теста 2019 = пересборка."""
    b, bad = builder(), []
    if not b["kontrol"]["ok"]:
        bad.append("контроль воспроизведения (POD/K11, 1e-12) не пройден")
    for n, t in b["files"].items():
        if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != t:
            bad.append(f"файл {n} не равен пересборке")
    rd = S.RYADY / "README.md"
    if not rd.exists() or rd.read_text(encoding="utf-8") != _readme(b):
        bad.append("README.md не равен пересборке (или sha файлов изменился)")
    bad += _series_bad(b)
    bad += PT.bad_files(*_zft(b))
    bad += R26.bad(S.SEL_ID, b["Z26"], S.DOCS / R26.DIR, SHOWN26)
    print("\n".join(bad) or "check: ок")
    return 1 if bad else 0


def _zft(b: dict) -> tuple:
    """(ряды full, ряды теста 2019) по горизонтам из сборки."""
    return {h: b["Z"][("full", h)] for h in S.HORIZONS}, {h: b["Z"][("test", h)] for h in S.HORIZONS}


def _readme(b: dict) -> str:
    """README рядов: sha256 — по файлам на диске (ряды, ряды теста 2019, файлы потерь), раздел про файлы потерь — из рядов движка."""
    Zf, Zt = _zft(b)
    shas = {f.name: X.sha(f) for f in sorted(S.RYADY.glob("HARJ_*")) if f.suffix in (".parquet", ".csv")}
    return X.readme(Zf, Zt, shas, b["c"].lam, b["c"].param, PX.section(Zf, Zt, shas))


def _series_bad(b: dict) -> list:
    bad = []
    for h in S.HORIZONS:
        src = X.frame(b["Z"][("full", h)])
        ref = X.frame(Dn.stored("full", h))
        for lab, p in (("parquet", S.RYADY / X.name(h, "parquet")), ("csv", S.RYADY / X.name(h, "csv"))):
            if not p.exists():
                bad.append(f"нет файла {p.name}")
                continue
            d = X.read_csv(p) if lab == "csv" else pd.read_parquet(p)
            try:
                pd.testing.assert_frame_equal(d[X.COLS].reset_index(drop=True), src[X.COLS], check_exact=False, rtol=1e-15, atol=0)
                pd.testing.assert_frame_equal(d[X.COLS].reset_index(drop=True), ref[X.COLS], check_exact=False, rtol=S.TOL, atol=0)
            except AssertionError as e:
                bad.append(f"{p.name}: {str(e).splitlines()[0]}")
        if X.csv_m17(h) is not None and abs(X.csv_m17(h) - Dn.numbers(b["Z"])["full"][h]) > 1e-12:
            bad.append(f"М17 из csv h{h} расходится")
        t = S.test_out(h)
        if not t.exists() or not _same(pd.read_parquet(t), b["Z"][("test", h)]):
            bad.append(f"{t.name}: ряд теста 2019 не равен пересборке")
        bad += _test_files_bad(h, b["Z"][("test", h)])
    return bad


def _test_files_bad(h: int, Zt: pd.DataFrame) -> list:
    """Файлы `ryady/HARJ_*_T2019_h{h}.*`: равны пересборке (1e-15) и сохранённому ряду `POD/K11` (1e-12), csv = parquet, М17 строк test2019 и val2018 равны движку."""
    bad, src = [], X.frame_t(Zt)
    ref = X.frame_t(Dn.stored("test", h))
    for ext in ("parquet", "csv"):
        p = S.RYADY / X.name_t(h, ext)
        if not p.exists():
            bad.append(f"нет файла {p.name}")
            continue
        d = X.read_csv(p) if ext == "csv" else pd.read_parquet(p)
        try:
            for r in (src, ref):
                pd.testing.assert_frame_equal(d[X.COLS_T].reset_index(drop=True), r[X.COLS_T], check_exact=False, rtol=1e-15 if r is src else S.TOL, atol=0, check_dtype=ext == "parquet")
        except AssertionError as e:
            bad.append(f"{p.name}: {str(e).splitlines()[0]}")
            continue
        for y, rol in X.ROL.items():
            if abs(M.m17(d[d["rol"] == rol], years=[y]) - M.m17(Zt, years=[y])) > 1e-12:
                bad.append(f"{p.name}: М17 строк {rol} расходится с движком")
    return bad


def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True)[list(a.columns)], check_exact=False, rtol=1e-15, atol=0)
    except AssertionError:
        return False
    return True
