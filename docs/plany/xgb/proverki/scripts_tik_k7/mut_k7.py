"""Пункт 7: подложенные ошибки в новом коде st15 (Т19у) и st20 (Т20в) против тестов пакета. Для каждого мутанта — копия models_v2 + тестов во временном каталоге ВНЕ репозитория, ОДНА замена, pytest.
Код пакета и тесты в рабочей копии не меняются. Запуск: OMP_NUM_THREADS=1 python3 mut_k7.py <каталог-вне-репозитория> [--all-tests] [--no-base] [--no-x] [имена мутантов]
По умолчанию — тесты st15_*, st20_* (+ st14_*); --all-tests — все test_gl3v_xgbtik_* (для выживших). Снимок матрицы и gains — ссылки только на чтение; ячейки SBER h5 2019 справок T12_18gp12 и T18gp_0 — копии (нужны реальному тесту st15)."""
import os, shutil, subprocess, sys, time
from pathlib import Path

R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_xgb")
args = list(sys.argv[1:])
W = Path(args.pop(0))
assert not str(W.resolve()).startswith(str(R)), "каталог мутантов должен быть вне репозитория"
ALL = "--all-tests" in args
ONLY = {a for a in args if not a.startswith("--")}
S15C, S15S, S20C, S20S, OC, F9 = "st15_cell.py", "st15_stages.py", "st20_cell.py", "st20_stages.py", "ocenka.py", "st9_forms.py"
MUT = [
    ("A1_usadka_1_minus_w", S15C, "    return base + w * (tree - base)\n", "    return base + (1.0 - w) * (tree - base)\n", "вес усадки: (1 − w) вместо w (0,75 вместо 0,25)"),
    ("A2_ves_stupeni_1_minus_w", S15S, '{"kind": "u", "w": w} for w in', '{"kind": "u", "w": 1.0 - w} for w in', "вес ступени T19u25 в реестре = 0,75"),
    ("A3_s2_obuch_ot_neusazhennyh", S15C, "yf, yte, yva = shrink(P.b_fin, P.t_fin, w),", "yf, yte, yva = shrink(P.b_fin, P.t_fin, 1.0),", "s²-обуч. от неусаженных деревьев (ŷ года усажен)"),
    ("A4_opora_validacii_po_itogovoj", S15C, "b_va=btr(c.va)", "b_va=bfin(c.va)", "опора валидации — по итоговой регрессии (видела валидационный год)"),
    ("A5_derevya_s_oporoj_nastrojki", S15C, "fin_t = _train(p, _mk(c.df, c.fin, c.cols, bfin, c.y), n, 1)", "fin_t = _train(p, _mk(c.df, c.fin, c.cols, btr, c.y), n, 1)", "деревья итоговой модели обучены с base_margin опоры настройки"),
    ("A6_chislo_derevev_minus_1", S15C, 'int(sm["n_estimators"])', 'int(sm["n_estimators"]) - 1', "число деревьев источника − 1"),
    ("A7_s2_val_ot_obucheniya", S15C, "cell._var(c.rv[c.va], c.y[c.va], yva)", "cell._var(c.rv[c.fin], c.y[c.fin], yf)", "s²-вал. посчитан по обучающим остаткам"),
    ("A8_klyuch_bez_w", S15S, '"w": sp["w"], "source": SOURCE,', '"source": SOURCE,', "ключ ячейки без веса усадки"),
    ("B1_vesa_perepleteny", S20C, "    return np.where(P.owner == own, 1.0, omega)\n", "    return np.where(P.owner == own, omega, 1.0)\n", "вес своих и чужих строк переставлен"),
    ("B2_ves_chuzhih_polovina", S20C, "    return np.where(P.owner == own, 1.0, omega)\n", "    return np.where(P.owner == own, 1.0, omega * 0.5)\n", "вес чужих строк — ω/2 (ω = 1 → 0,5)"),
    ("B3_base_margin_chuzhoj_bumagi", S20C, "        bs.append(np.asarray(base(mask), dtype=float))\n",
     "        _o = list(cs.values())[(k + 1) % len(cs)]\n        bs.append(np.resize(np.asarray((_o.btr[0](_o.tr) if which == 'tr' else _o.bfin[0](_o.fin)), dtype=float), int(mask.sum())))\n",
     "base_margin строк бумаги k — опора следующей бумаги"),
    ("B4_chuzhoe_budushchee_v_itoge", S20C, 'mask, base = (c.tr, c.btr[0]) if which == "tr" else (c.fin, c.bfin[0])', 'mask, base = (c.tr, c.btr[0]) if which == "tr" else (c.fin | c.te, c.bfin[0])',
     "в обучение итога входят строки прогнозного года всех бумаг"),
    ("B5_chuzhaya_validaciya_v_nastrojke", S20C, 'mask, base = (c.tr, c.btr[0]) if which == "tr" else (c.fin, c.bfin[0])', 'mask, base = (c.tr | c.va, c.btr[0]) if which == "tr" else (c.fin, c.bfin[0])',
     "в обучение настройки входит валидационный год всех бумаг"),
    ("B6_s2_val_ot_itogovoj", S20C, "        yv = mv[t].predict(_mk(c.df, c.va, c.cols, c.btr[0]))\n        s2_val", "        yv = mf[t].predict(_mk(c.df, c.va, c.cols, c.btr[0]))\n        s2_val",
     "s²-вал. и остатки — по итоговой модели, видевшей валидационный год"),
    ("B7_prognoz_s_oporoj_nastrojki", S20C, "        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.bfin[0]))\n        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.bfin[0])))\n        yv = mv[t]",
     "        yhat = mf[t].predict(_mk(c.df, c.te, c.cols, c.btr[0]))\n        s2_tr = cell._var(c.rv[c.fin], c.y[c.fin], mf[t].predict(_mk(c.df, c.fin, c.cols, c.bfin[0])))\n        yv = mv[t]",
     "прогноз года итоговой моделью с base_margin опоры настройки"),
    ("B8_n_po_budushchim_yakoryam", S20C, 'per_year = load_per_year(sp["source"], h, year, grid, root)', 'per_year = load_per_year(sp["source"], h, year + 1, grid, root)', "число деревьев — по кривым якорей до Y+1"),
    ("B9_vladelec_vseh_stroka_0", S20C, "        ow.append(np.full(int(mask.sum()), k))\n", "        ow.append(np.zeros(int(mask.sum()), dtype=int))\n", "владелец всех строк пула — бумага 0"),
    ("B10_klyuch_bez_omega", S20S, '"omega": sp["omega"], "point": POINT,', '"point": POINT,', "ключ ячейки без ω"),
    ("F1_forma_T2a_delitel_4", OC, '("T2a", rows["s2_tr"] / 2)', '("T2a", rows["s2_tr"] / 4)', "форма T2a: c = 0,25 вместо 0,5"),
    ("F2_forma_T2c30_c_035", F9, '"T2c30": 0.30', '"T2c30": 0.35', "форма T2c30: c = 0,35 вместо 0,30"),
]


def skeleton(dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(R / "models_v2", dst / "models_v2", ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "tests").mkdir()
    for f in (R / "tests").glob("test_gl3v_xgbtik_*.py"):
        shutil.copy(f, dst / "tests" / f.name)
    cfg = dst / "moex_volatility/data/prepared"
    cfg.mkdir(parents=True)
    shutil.copy(R / "moex_volatility/data/prepared/config.json", cfg / "config.json")
    t = dst / "docs/plany/xgb/tik"
    t.mkdir(parents=True)
    xd = dst / "data/regen/gl3v/XGBTIK"
    for st in ("T1", "T12_18gp12", "T18gp_0"):
        (xd / "cells" / st).mkdir(parents=True)
        for f in (R / "data/regen/gl3v/XGBTIK/cells" / st).iterdir():
            if (st == "T1" and f.stem.rsplit("_", 1)[-1] in {"2017", "2018", "2019", "2020", "2021"}) or (st != "T1" and f.name.startswith("SBER_h5_2019.")):
                shutil.copy(f, xd / "cells" / st / f.name)
    (xd / "matrica_234.parquet").symlink_to(R / "data/regen/gl3v/XGBTIK/matrica_234.parquet")
    (xd / "gains").symlink_to(R / "data/regen/gl3v/XGBTIK/gains")
    for n in ("SETKA.csv", "SETKA_T5.csv", "VHODY_SHA.csv", "POPYTKI.csv"):
        if (R / "docs/plany/xgb/tik" / n).exists():
            shutil.copy(R / "docs/plany/xgb/tik" / n, t / n)


def run(dst: Path):
    t0 = time.time()
    sel = ["tests"] if ALL else sorted(str(p.relative_to(dst)) for g in ("st15", "st20") for p in (dst / "tests").glob(f"test_gl3v_xgbtik_{g}_*.py"))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *([] if "--no-x" in sys.argv else ["-x"]), "--no-header", *sel], cwd=dst, capture_output=True, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(dst / "tests") + ":" + str(dst)})
    tail = [l for l in p.stdout.strip().splitlines() if l.strip()]
    failed = [l for l in tail if l.startswith("FAILED")]
    summ = [l for l in tail if (" passed" in l or " failed" in l or " skipped" in l) and " in " in l]
    return p.returncode, ((" ; ".join(l.replace("FAILED tests/", "")[:110] for l in failed[:4]) + " | упало: " + str(len(failed)) + " | " + (summ[-1][:80] if summ else "")) if failed else (summ[-1][:170] if summ else tail[-1][:170] if tail else p.stderr[-170:])), round(time.time() - t0)


if __name__ == "__main__":
    if "--no-base" not in sys.argv:
        base = W / "base"
        skeleton(base)
        print("БАЗА (без мутации):", run(base), flush=True)
        shutil.rmtree(base)
    for name, f, old, new, desc in MUT:
        if ONLY and name not in ONLY:
            continue
        d = W / name
        skeleton(d)
        pf = d / "models_v2/gl3v/xgbtik" / f
        s = pf.read_text()
        if old not in s:
            print(name, "МУТАЦИЯ НЕ ПРИМЕНИЛАСЬ", flush=True)
            shutil.rmtree(d)
            continue
        pf.write_text(s.replace(old, new, 1))
        rc, msg, sec = run(d)
        print(f"{name}\t{'ПОЙМАН' if rc != 0 else 'НЕ ПОЙМАН'}\t{sec}с\t{desc}\t{msg}", flush=True)
        shutil.rmtree(d)
