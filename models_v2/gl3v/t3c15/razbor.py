"""T3C15, лист Р8-L15: разбор LightGBM h1 и h22 на dev (t⁺ ≤ 31.12.2021): где проигрывает HAR-J / XGBoost / GRU, уровень (калибровка) или форма.

Только сохранённые ряды, без обучения и без full. Окно — строгое dev (`m17_extra.strict`), 17 бумаг, годы 2017–2021. Потеря строки — QLIKE r − ln r − 1, r = RV/f; М17 — среднее по бумагам
средних потерь бумаги (`common.m17`). Диагностика уровня/формы — «оракул» (множитель или (a, b) подобраны по самому году, в выбор не идёт): верхняя граница того, что может дать любая калибровка.
Для моделей с несколькими зёрнами потеря строки — среднее потерь зёрен (61), прогноз для диагностики — геометрическое среднее зёрен.

python3 -W ignore -m models_v2.gl3v.t3c15.razbor --write | --check     (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from models_v2.gl3v.common import m17, m17_extra
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.stat import series as sser

OUT = ROOT / "docs/otchety/gl3v/T3/C15/RAZBOR.md"
R = ROOT / "data/regen/gl3v"
YEARS = list(range(2017, 2022))
SEEDS = (42, 43, 44)


def _files(h: int) -> dict:
    """Ряды разбора по горизонтам: имя → список файлов зёрен (КЛ0/КЛ версии — как в манифесте FIX)."""
    if h == 1:
        return {"LightGBM": [R / f"T3/T3c2.RG4.h1.s{s}.parquet" for s in SEEDS]}
    return {"LightGBM": [R / "T3/T3c3.F3.h22.s0.parquet"], "GRU": [R / "M7/M7-GRU-dev_h22.parquet"]}


def models(h: int) -> dict:
    """{модель: список кадров зёрен (date, ticker, rv, f)}: LightGBM — основа решений (h1: RG4 с K1p; h22: F3), остальные — версии манифеста FIX."""
    out = {m: [sser.read_frame(p) for p in ps] for m, ps in _files(h).items()}
    pick = {1: (("HAR-J", "T1S5.h1.Z.K1E1", "KL0"), ("XGBoost", "T2S5.S1", "KL1")), 22: (("HAR-J", "T1c10.J1b", "KL0"), ("XGBoost", "T2S4.Kc", "KL0"))}[h]
    for name, sid, kl in pick:
        out[name] = sser.version_frames(sser.find_version(h, sid, kl), "dev")
    return out


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def prepare(h: int) -> pd.DataFrame:
    """Строгое dev-окно, общие ключи всех моделей; столбцы: date, ticker, year, rv, и на модель — L_<m> (потеря, среднее по зёрнам), lf_<m> (ln геом. среднего прогноза)."""
    ms = models(h)
    base = None
    for name, fr in ms.items():
        d = None
        for i, x in enumerate(fr):
            x = x[x["rv"] > 0].copy()
            x["date"] = pd.to_datetime(x["date"])
            x = m17_extra.strict(x, h).sort_values(["ticker", "date"]).reset_index(drop=True)
            x = x.assign(L=qlike(x["rv"], x["f"]), lf=np.log(x["f"].to_numpy(float)))
            d = x[["date", "ticker", "rv", "L", "lf"]].copy() if d is None else d.assign(L=d["L"] + x["L"].to_numpy(), lf=d["lf"] + x["lf"].to_numpy())
            assert d["date"].equals(x["date"]) and d["ticker"].equals(x["ticker"]), f"{name}: ключи зёрен не совпали"
        d["L"], d["lf"] = d["L"] / len(fr), d["lf"] / len(fr)
        d = d.rename(columns={"L": f"L_{name}", "lf": f"lf_{name}"})
        base = d if base is None else base.merge(d.drop(columns="rv"), on=["date", "ticker"], how="inner")
    base["year"] = base["date"].dt.year
    return base[base["year"].isin(YEARS)].reset_index(drop=True)


def m17_of(D: pd.DataFrame, col: str) -> float:
    return float(m17.m17(m17.per_ticker(D, [col], YEARS))[col])


def _fit_ab(lrv: np.ndarray, lf: np.ndarray) -> np.ndarray:
    """(a, b) в f' = exp(a + b·ln f), минимум средней QLIKE на группе (оракул)."""
    obj = lambda p: float(np.mean(np.exp(lrv - p[0] - p[1] * lf) + p[0] + p[1] * lf - lrv - 1.0))
    c = float(np.log(np.mean(np.exp(lrv - lf))))
    return minimize(obj, np.array([c, 1.0]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 2000}).x


def oracle(D: pd.DataFrame, m: str) -> pd.DataFrame:
    """Строки D + потери f_g и оракулов: raw, уровень (год, все бумаги), уровень (бумага × год), уровень + наклон (бумага × год); ln(RV/f_g) для смещения."""
    lrv, lf = np.log(D["rv"].to_numpy(float)), D[f"lf_{m}"].to_numpy(float)
    out = D[["date", "ticker", "year"]].copy()
    out["raw"] = qlike(D["rv"], np.exp(lf))
    out["e"] = lrv - lf
    ratio = pd.Series(np.exp(lrv - lf), index=D.index)
    cy = ratio.groupby(D["year"]).transform("mean")
    out["lvl_year"] = qlike(D["rv"], np.exp(lf) * cy)
    cty = ratio.groupby([D["ticker"], D["year"]]).transform("mean")
    out["lvl_ty"] = qlike(D["rv"], np.exp(lf) * cty)
    ab = np.empty(len(D))
    for _, ix in D.groupby(["ticker", "year"]).indices.items():
        a, b = _fit_ab(lrv[ix], lf[ix])
        ab[ix] = qlike(D["rv"].to_numpy(float)[ix], np.exp(a + b * lf[ix]))
    out["lvl_slope_ty"] = ab
    return out


def tbl(rows: list, head: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def seed_files(h: int) -> list:
    """Файлы зёрен LightGBM для оценки дисперсии зёрен: h1 — основа `T3c2.RG4` (K1p), h22 — `T3c3.NOES` (F3 = их геометрическое среднее)."""
    return [R / (f"T3/T3c2.RG4.h1.s{s}.parquet" if h == 1 else f"T3/T3c3.NOES.h22.s{s}.parquet") for s in SEEDS]


def seed_ceiling(h: int) -> tuple:
    """(М17 средней потери зёрен, М17 потери геом. среднего зёрен, оценка ещё одного выигрыша при бесконечном числе зёрен = половина выигрыша 1→3)."""
    fr = [m17_extra.strict(sser.read_frame(p).query("rv > 0"), h) for p in seed_files(h)]
    k = ["date", "ticker"]
    lf = np.mean([np.log(x["f"].to_numpy(float)) for x in fr], axis=0)
    A = fr[0][k + ["rv"]].assign(Lb=np.mean([qlike(x["rv"], x["f"]) for x in fr], axis=0), Lg=qlike(fr[0]["rv"], np.exp(lf)))
    A["year"] = pd.to_datetime(A["date"]).dt.year
    a, g = (float(m17.m17(m17.per_ticker(A, [c], YEARS))[c]) for c in ("Lb", "Lg"))
    return a, g, (a - g) / 2.0


PATH_TARGETS = {"T22 (цель — ln среднего RV [t+1, t+22], C6)": "T3/T3c6.T22.h22.s{s}.parquet", "AG (один набор на окно, C9)": "T3/T3c9.AG.h22.s{s}.parquet"}


def calib_ceiling(D0: pd.DataFrame, lf: np.ndarray) -> list:
    """М17 прогноза exp(lf) без калибровки и после оракула: множитель на весь dev; (a, b) на весь dev; (a, b) на каждый год (все бумаги). Оракул — потолок честной КЛ."""
    lrv = np.log(D0["rv"].to_numpy(float))
    y = D0["year"].to_numpy()

    def m(f):
        o = D0[["ticker", "year"]].assign(x=qlike(D0["rv"], f))
        return float(m17.m17(m17.per_ticker(o, ["x"], YEARS))["x"])

    raw = m(np.exp(lf))
    c = np.exp(lrv - lf).mean()
    a, b = _fit_ab(lrv, lf)
    fy = np.empty(len(lf))
    for yr in YEARS:
        ix = np.where(y == yr)[0]
        ay, by = _fit_ab(lrv[ix], lf[ix])
        fy[ix] = np.exp(ay + by * lf[ix])
    return [raw, m(np.exp(lf) * c), m(np.exp(a + b * lf)), m(fy), float(b)]


def path_results(D: pd.DataFrame) -> dict:
    """{ряд: [raw, множитель, (a, b) весь dev, (a, b) по годам, b]} для F3, T22, AG на общих ключах dev (оракулы, М17)."""
    base = D[["date", "ticker", "year", "rv", "lf_LightGBM"]].rename(columns={"lf_LightGBM": "lf_F3"})
    sets = {"F3 (NOES, цель — RV дня t+22)": base["lf_F3"].to_numpy(float)}
    keys = base[["date", "ticker"]]
    for name, tpl in PATH_TARGETS.items():
        lfs = []
        for s in SEEDS:
            x = sser.read_frame(R / tpl.format(s=s))
            x["date"] = pd.to_datetime(x["date"])
            m = keys.merge(x[["date", "ticker", "f"]], on=["date", "ticker"], how="left")
            assert m["f"].notna().all() and len(m) == len(base), f"{name}: ряд не покрывает ключи dev"
            lfs.append(np.log(m["f"].to_numpy(float)))
        sets[name] = np.mean(lfs, axis=0)
    return {name: calib_ceiling(base, lf) for name, lf in sets.items()}


def path_target_section(D: pd.DataFrame) -> str:
    """h22: потолок калибровки для целей-путей (T22, AG) против NOES на общих ключах dev — вопрос «спасает ли калибровка уровня/наклона путь-цель»."""
    res, rows = path_results(D), []
    ref = next(iter(res.values()))
    for name, (raw, lvl, ab, aby, b) in res.items():
        rows.append([name, f"{raw:.4f}", f"{lvl:.4f}", f"{ab:.4f}", f"{aby:.4f}", f"{b:.3f}", f"{(1 - ab / ref[2]) * 100:+.2f}", f"{(1 - aby / ref[3]) * 100:+.2f}"])
    return "\n".join(["\n### Цель-путь на h22: потолок любой калибровки (оракул, М17, общие ключи dev)\n",
                      tbl(rows, ["ряд", "raw", "множитель на весь dev", "(a, b) на весь dev", "(a, b) на каждый год", "b (весь dev)", "лучше F3 при (a, b) весь dev, %", "лучше F3 при (a, b) по годам, %"]),
                      "\nОракул подобран по самому окну (2 параметра на 21 тыс. строк — слабая подгонка; 10 параметров по годам — слабая). Если ряд цели-пути даже после оракула не лучше raw F3, никакая КЛ уровня и наклона его не спасёт."])


def err_stats(D: pd.DataFrame, m: str) -> dict:
    """Ошибка e = ln RV − ln f модели m: дисперсия, доля общей по дате части (среднее по бумагам на дату), дисперсия остатка, эксцесс, асимметрия."""
    e = np.log(D["rv"].to_numpy(float)) - D[f"lf_{m}"].to_numpy(float)
    s = pd.Series(e, index=D.index)
    common = s.groupby(D["date"]).transform("mean")
    return {"var": float(np.var(e)), "common_pct": float(np.var(common)) / float(np.var(e)) * 100, "idio_var": float(np.var(e - common)), "kurt": float(s.kurt()), "skew": float(s.skew())}


def ceilings() -> dict:
    """Числа-потолки для карточки и отчёта C15 (только из рядов dev): по горизонтам h1, h22 — зёрна, общая доля и эксцесс ошибки LightGBM, оракулы уровня/наклона, цели-пути (h22)."""
    out = {}
    for h in (1, 22):
        D = prepare(h)
        a, g, more = seed_ceiling(h)
        e = err_stats(D, "LightGBM")
        o = oracle(D, "LightGBM")
        v = {k: float(m17.m17(m17.per_ticker(o, [k], YEARS))[k]) for k in ("raw", "lvl_year", "lvl_ty", "lvl_slope_ty")}
        p = f"h{h}_"
        out |= {p + "seed_more_pct": more / a * 100, p + "seed_gain13_pct": (1 - g / a) * 100, p + "common_pct": e["common_pct"], p + "kurt": e["kurt"], p + "skew": e["skew"],
                p + "har_common_pct": err_stats(D, "HAR-J")["common_pct"], p + "need1": 100.0 / e["common_pct"],
                p + "level_year_pct": (1 - v["lvl_year"] / v["raw"]) * 100, p + "level_ty_pct": (1 - v["lvl_ty"] / v["raw"]) * 100, p + "level_slope_ty_pct": (1 - v["lvl_slope_ty"] / v["raw"]) * 100,
                p + "m17_raw": v["raw"], p + "har_var_ratio": err_stats(D, "HAR-J")["var"] / e["var"]}
        if h == 1:
            out[p + "xgb_common_pct"] = err_stats(D, "XGBoost")["common_pct"]
        else:
            res = path_results(D)
            ref = next(iter(res.values()))
            for name, key in zip(res, ("f3", "t22", "ag")):
                out[f"{p}path_{key}_raw"] = res[name][0]
                out[f"{p}path_{key}_ab_vs_f3_pct"] = (1 - res[name][2] / ref[2]) * 100
                out[f"{p}path_{key}_aby_vs_f3_pct"] = (1 - res[name][3] / ref[3]) * 100
                out[f"{p}{key}_deficit_pct"] = -out[f"{p}path_{key}_ab_vs_f3_pct"]
            out[p + "f3_ab_gain_pct"] = (1 - ref[2] / ref[0]) * 100
            out[p + "f3_b"] = ref[4]
    return out


def extra_sections(D: pd.DataFrame, ms: list, h: int) -> str:
    """Дисперсия зёрен и общая/идиосинкратическая доля ошибки (диагностика потолков)."""
    a, g, more = seed_ceiling(h)
    s1 = ["\n### Потолок от уменьшения дисперсии зёрен (три зерна → бесконечность)\n",
          tbl([[f"{a:.4f}", f"{g:.4f}", f"{(1 - g / a) * 100:.2f} %", f"{more / a * 100:.2f} %"]], ["М17: среднее потерь зёрен", "М17: геом. среднее прогнозов", "выигрыш от 1→3 зёрен", "оценка дополнительного выигрыша 3→∞ (половина)"]),
          "\nВыражение: потеря ≈ L* + cσ²/K, где K — число зёрен; выигрыш 1→3 равен (2/3)cσ², 3→∞ — (1/3)cσ² = половина первого. Это верхняя граница того, что даст любое усреднение / бэггинг без изменения модели."]
    # общая (средняя по бумагам на дату) и идиосинкратическая часть ошибки и цели
    rows = []
    for m in ms:
        t = err_stats(D, m)
        rows.append([m, f"{t['var']:.4f}", f"{t['common_pct']:.1f} %", f"{t['idio_var']:.4f}", f"{t['kurt']:.2f}", f"{t['skew']:+.2f}"])
    lrv = pd.Series(np.log(D["rv"].to_numpy(float)), index=D.index)
    dem = lrv - lrv.groupby(D["ticker"]).transform("mean")
    cm = dem.groupby(D["date"]).transform("mean")
    s2 = ["\n### Общая (рыночная) и идиосинкратическая часть ошибки ln(RV/f)\n", tbl(rows, ["модель", "дисперсия ошибки", "доля общей по дате части", "дисперсия идиосинкратической", "эксцесс ошибки", "асимметрия"]),
          f"\nДоля общей по дате части в дисперсии ln RV (внутри бумаги): {float(np.var(cm)) / float(np.var(dem)) * 100:.1f} %."]
    return "\n".join(s1 + s2 + ([path_target_section(D)] if h == 22 else []))


def section(h: int) -> str:
    D = prepare(h)
    ms = [c[2:] for c in D.columns if c.startswith("L_")]
    names = [f"L_{m}" for m in ms]
    q = {m: m17_of(D, f"L_{m}") for m in ms}
    out = [f"## h = {h}\n", f"Строк в общем окне: {len(D)}; бумаг {D['ticker'].nunique()}; годы {YEARS[0]}–{YEARS[-1]}; модели: {', '.join(ms)}. LightGBM — " + ("основа решений `T3c2.RG4` (K1p), три зерна." if h == 1 else "`T3c3.F3` (NOES, без калибровки).")]
    out += ["\n### М17 dev и разность к LightGBM\n", tbl([[m, f"{q[m]:.4f}", f"{(1 - q[m] / q['LightGBM']) * 100:+.2f}"] for m in ms], ["модель", "М17 dev", "лучше LightGBM, %"])]
    # по годам (пул строк года, среднее по бумагам бумаги-года)
    yy = D.groupby(["year", "ticker"])[names].mean().groupby("year").mean()
    out += ["\n### Потеря по годам (среднее по бумагам; пул строк бумаги в году)\n", tbl([[y] + [f"{yy.loc[y, f'L_{m}']:.4f}" for m in ms] + [f"{(1 - yy.loc[y, 'L_HAR-J'] / yy.loc[y, 'L_LightGBM']) * 100:+.1f}", f"{(1 - yy.loc[y, 'L_XGBoost'] / yy.loc[y, 'L_LightGBM']) * 100:+.1f}"] for y in YEARS],
                                                                          ["год"] + ms + ["HAR-J лучше LGB, %", "XGB лучше LGB, %"])]
    # по бумагам
    tt = D.groupby("ticker")[names].mean()
    out += ["\n### Потеря по бумагам (dev)\n", tbl([[t] + [f"{tt.loc[t, f'L_{m}']:.4f}" for m in ms] + [f"{(1 - tt.loc[t, 'L_HAR-J'] / tt.loc[t, 'L_LightGBM']) * 100:+.1f}"] for t in tt.index], ["бумага"] + ms + ["HAR-J лучше LGB, %"])]
    n_h = int((tt["L_HAR-J"] < tt["L_LightGBM"]).sum())
    out.append(f"\nБумаг, где HAR-J лучше LightGBM: {n_h} из 17; XGBoost лучше LightGBM: {int((tt['L_XGBoost'] < tt['L_LightGBM']).sum())} из 17.")
    # по уровню σ: терцили прогноза HAR-J (общая для всех моделей группировка; диагностика, не правило)
    c = pd.qcut(D["lf_HAR-J"], 3, labels=["низкий", "средний", "высокий"])
    gg = D.assign(g=c).groupby("g", observed=True)[names].mean()
    cnt = D.groupby(c, observed=True).size()
    out += ["\n### По уровню σ (терцили ln f HAR-J по всему dev; потеря строки, пул)\n", tbl([[g, int(cnt[g])] + [f"{gg.loc[g, f'L_{m}']:.4f}" for m in ms] + [f"{(1 - gg.loc[g, 'L_HAR-J'] / gg.loc[g, 'L_LightGBM']) * 100:+.1f}"] for g in gg.index], ["терциль", "строк"] + ms + ["HAR-J лучше LGB, %"])]
    # год × терциль: разность LGB − HAR-J в вкладе в средний убыток
    yt = D.assign(g=c, d=D["L_LightGBM"] - D["L_HAR-J"]).groupby(["year", "g"], observed=True)["d"].mean().unstack()
    out += ["\n### Разность потерь LightGBM − HAR-J (>0 — LightGBM хуже), год × терциль σ\n", tbl([[y] + [f"{yt.loc[y, g]:+.4f}" for g in yt.columns] for y in yt.index], ["год"] + list(yt.columns))]
    # уровень против формы
    rows, bias = [], []
    for m in ms:
        o = oracle(D, m)
        base = float(m17.m17(m17.per_ticker(o, ["raw"], YEARS))["raw"])
        v = {k: float(m17.m17(m17.per_ticker(o, [k], YEARS))[k]) for k in ("lvl_year", "lvl_ty", "lvl_slope_ty")}
        rows.append([m, f"{base:.4f}"] + [f"{v[k]:.4f} ({(1 - v[k] / base) * 100:.1f} %)" for k in v])
        e = o.groupby("year")["e"].mean()
        bias.append([m] + [f"{e.loc[y]:+.3f}" for y in YEARS] + [f"{o['e'].std():.3f}"])
    out += [extra_sections(D, ms, h)]
    out += ["\n### Уровень (калибровка) против формы: оракул-потолок (М17, прогноз — геом. среднее зёрен)\n",
            tbl(rows, ["модель", "raw", "уровень: множитель на год, все бумаги", "уровень: множитель бумага × год", "уровень + наклон: (a, b) бумага × год"]),
            "\nСмысл. «Уровень» — выигрыш, который дала бы идеальная калибровка среднего множителя (подобранная задним числом по самому году): честная КЛ не превзойдёт. «Наклон» — выигрыш от идеальной подстройки амплитуды формы (b ≠ 1). Остаток после обоих — форма (какие дни прогноз ставит выше/ниже) и шум.",
            "\n### Смещение ln(RV/f) по годам (среднее; <0 — прогноз завышен) и σ ошибки\n", tbl(bias, ["модель"] + [str(y) for y in YEARS] + ["σ(ln RV/f)"])]
    return "\n".join(out)


def build() -> str:
    head = ("# RAZBOR — LightGBM h1 и h22, разбор на dev (Р8-L15, C15)\n\nСтатус: разработка 2017–2021 (строгое окно t⁺ ≤ 31.12.2021), диагностика сохранённых рядов; не регистрация, не выбор, full не читался. "
            "Оракулы — потолок, а не результат. Генератор `python3 -W ignore -m models_v2.gl3v.t3c15.razbor --write|--check`; sha входов — ниже.\n")
    fs = sorted({p for h in (1, 22) for ps in list(_files(h).values()) + [seed_files(h)] for p in ps} | {R / t.format(s=s) for t in PATH_TARGETS.values() for s in SEEDS})
    sha = hashlib.sha256(b"".join(p.read_bytes() for p in fs)).hexdigest()[:16]
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    return head + "\n" + section(1) + "\n\n" + section(22) + f"\n\n---\nsha кода {code}; sha рядов LightGBM/GRU {sha}; версии HAR-J/XGBoost — из `FIX/FIX_h{{1,22}}.json`.\n"


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: razbor --write | --check", file=sys.stderr)
        return 2
    txt = build()
    if argv[0] == "--check":
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == txt
        print("ОК: отчёт совпал с пересборкой" if ok else "РАСХОЖДЕНИЕ: отчёт ≠ пересборке")
        return 0 if ok else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(txt, encoding="utf-8")
    print(f"записано {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
