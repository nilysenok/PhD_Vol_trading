"""В19-SV5: диагностика одной командой (PORYADOK.md, до счёта). Пишет diag/*.csv, печатает сводку.

Первая строка — известный ответ (GF175 0,369363; H5-7.SREZ 0,361472). Затем: guard (отказ на t⁺ > 2021-12-31), разложение теста 2019
по замороженным величинам (описание протокола), D1 (H5-60), D2 (H5-61), D3 / D4 (линейные заменители H5-62 / H5-63). Обучений бустинга нет.
Строки, добавленные после первого запуска, помечены «↺» (причина — в OTCHET_V19_SV5.md, разд. «Отступления»).
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sv5lib as V  # noqa: E402
from sv5lib import K, R, S, Ly  # noqa: E402

OUT = Path(__file__).resolve().parent
REF57 = 0.361472
COLS = ["М17 база", "М17 dev", "эффект dev, %", "год 2017, %", "год 2018, %", "год 2019, %", "год 2020, %", "год 2021, %",
        "лет лучше из 5", "худший год, %", "бумаг лучше из 17", "p DM", "зерно 42, %", "зерно 43, %", "зерно 44, %",
        "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект только MTLR, %", "вклад хвоста 2019 в эффект, п. М17",
        "доля строк меняет", "ср. множитель G/F (все)", "ср. |ln G/F| (все)"]
SHOW = ["строка", "М17 dev", "эффект dev, %", "год 2017, %", "год 2018, %", "год 2019, %", "год 2020, %", "год 2021, %",
        "бумаг лучше из 17", "p DM", "эффект без хвоста 2019, %", "эффект без MTLR, %", "эффект только MTLR, %"]


def stamp() -> None:
    p = OUT / "RUN.csv"
    now = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    first = pd.read_csv(p)["первый запуск"].iloc[0] if p.exists() else now
    sha = hashlib.sha256((OUT.parent / "PORYADOK.md").read_bytes()).hexdigest()
    pd.DataFrame([{"первый запуск": first, "последний запуск": now, "sha256 PORYADOK.md": sha}]).to_csv(p, index=False)


def guard_selftest() -> None:
    bad = pd.DataFrame({"date": [pd.Timestamp("2021-12-27")], "tp": [pd.Timestamp("2022-01-03")]})
    try:
        K.guard(bad)
    except K.Leak:
        print("guard: OK (строка с t⁺ 2022-01-03 — отказ)")
        return
    raise SystemExit("guard: НЕ отказал")


def m17_rows(frames: list, col: str, mask_fn=None) -> tuple:
    L = K.losses(frames, col)
    if mask_fn is not None:
        L = L[mask_fn(L)].reset_index(drop=True)
    tail = (L["tp"] > S.LAST19).to_numpy()
    mt = (L["ticker"] == "MTLR").to_numpy()
    return K.m17(L), K.contrib(L, ~tail), K.contrib(L, tail & mt), K.contrib(L, tail & ~mt), len(L)


def row(name: str, base: list, cand: list) -> dict:
    m = S.metrics(base, cand)
    return {"строка": name} | {c: m.get(c, np.nan) for c in COLS}


def _test(frames: list) -> list:
    return [f[f["part"] == "test"].reset_index(drop=True) for f in frames]


def decomposition(data: dict, dev57: list) -> pd.DataFrame:
    """Тест 2019 (4 284 строки): КЛ1 и w заморожены / PIT в четырёх сочетаниях; GF175 без среза; оракулы уровня и w (не гипотеза)."""
    fz, dev = data["fz"], data["dev"]
    y19 = lambda L: (L["date"].dt.year == 2019).to_numpy()  # noqa: E731
    rows = []

    def add(name, frames, col, mask, note):
        m, head, tm, to, n = m17_rows(frames, col, mask)
        rows.append({"ряд": name, "М17 тест 2019": m, "строк": n, "вклад головы": head, "вклад хвоста MTLR": tm,
                     "вклад хвоста прочих": to, "примечание": note})
    add("GF175: КЛ1 заморожен", _test(fz), "F", None, "действующий протокол без среза")
    add("GF175: КЛ1 PIT (строки 2019 dev)", dev, "F", y19, "размороженный")
    zz, pz = R.run_frames(fz, R.STAGES["H5-7"], frozen=True)
    add("H5-7: КЛ1 заморожен, w заморожен", _test(zz), "G", None, "действующее число")
    zp, pp = R.run_frames(fz, R.STAGES["H5-7"], frozen=False, guard=True)
    add("H5-7: КЛ1 заморожен, w PIT", _test(zp), "G", None, "w по парам 2019 по мере закрытия")
    add("H5-7: КЛ1 PIT, w PIT (строки 2019 dev)", dev57, "G", y19, "общий ряд")
    dz, _ = R.run_frames(dev, R.STAGES["H5-7"], frozen=True)
    add("H5-7: КЛ1 PIT, w заморожен (строки 2019 dev)", dz, "G", y19, "")
    TZ = _test(zz)
    best = (np.inf, 1.0)
    for c in np.exp(np.linspace(-0.6, 0.6, 121)):
        best = min(best, (K.m17(K.losses([t.assign(H=t["G"] * c) for t in TZ], "H")), c))
    add(f"оракул, не гипотеза: H5-7 × лучший множитель уровня 2019 ({best[1]:.3f})",
        [t.assign(H=t["G"] * best[1]) for t in TZ], "H", None, "просмотр теста; не PIT")
    bw = (np.inf, 0.0)
    for w in Ly.GW:
        G = [t.assign(H=Ly.xs(t["F"].to_numpy(float), np.log(t["m252"].to_numpy(float)), w, Ly.Dates(t["date"].to_numpy()))) for t in _test(fz)]
        bw = min(bw, (K.m17(K.losses(G, "H")), w))
    rows.append({"ряд": f"оракул, не гипотеза: лучший постоянный w на 2019 ({bw[1]})", "М17 тест 2019": bw[0], "примечание": "просмотр теста; не PIT"})
    wz = [sorted({float(x) for x in np.round(p["p1"][(f["part"] == "test").to_numpy()], 3)}) for f, p in zip(zz, pz)]
    wp = [sorted({float(x) for x in np.round(p["p1"][(f["part"] == "test").to_numpy()], 3)}) for f, p in zip(zp, pp)]
    rows.append({"ряд": "значения", "примечание": f"КЛ1 заморожен {', '.join(f'{c:.4f}' for c in data['c_frozen'])}; w заморожен {wz}; w PIT на строках 2019 {wp}"})
    return pd.DataFrame(rows)


def har_rows(data: dict, keys: pd.DataFrame) -> pd.DataFrame:
    Q = V.har_panel(data["P"])
    fr0 = K.guard(keys.copy())
    hf = V.har_forecasts(Q, keys)
    raw = V.har_forecasts(Q, keys, drop_defect=False)
    hrows = []
    for kl in ("KL1", "KL3"):
        Fh = {k: V.kl_vec(fr0, v, kl) for k, v in hf.items()}
        HA = [fr0.assign(F=Fh["A"])]
        tag = "" if kl == "KL1" else "↺ "
        hrows.append({"строка": f"{tag}HAR A (ln RV(t+5), МНК, {kl}) — М17", "М17 dev": K.m17(K.losses(HA, "F"))})
        for name, k in [("H5-62 заменитель: B ln среднего RV(t+3…t+7)", "B"), ("H5-62 заменитель: C ln среднего RV(t+1…t+5)", "C"),
                        ("↺ H5-62 заменитель: Bg среднее ln RV(t+3…t+7)", "Bg"), ("H5-63 справочно: гамма-GLM", "G")]:
            hrows.append(row(f"{tag}{name}, {kl}", HA, [fr0.assign(F=Fh["A"], G=Fh[k])]))
        if kl == "KL1":
            hrows.append(row("H5-63 заменитель: гамма-GLM, без калибровки (к A + КЛ1)", HA, [fr0.assign(F=Fh["A"], G=hf["G"])]))
            Fa = V.kl_vec(fr0, raw["A"], "KL1")
            hrows.append(row("↺ H5-63 как в первом запуске: дефект IRAO в обучении, гамма без калибровки (к A + КЛ1 того же обучения)",
                             [fr0.assign(F=Fa)], [fr0.assign(F=Fa, G=raw["G"])]))
    return pd.DataFrame(hrows)


def main() -> int:
    stamp()
    data = R.load()
    dev = data["dev"]
    m0 = K.m17(K.losses(dev, "F"))
    dev57, _ = R.run_frames(dev, R.STAGES["H5-7"])
    m57 = K.m17(K.losses(dev57, "G"))
    print(f"М17 dev GF175 {m0:.6f} · H5-7.SREZ {m57:.6f}  (ref 0.369363 / 0.361472; |Δ| {abs(m0 - K.REF_DEV):.1e} / {abs(m57 - REF57):.1e})")
    assert abs(m0 - K.REF_DEV) < 5e-7 and abs(m57 - REF57) < 5e-7
    guard_selftest()
    dg = V.gamma_selftest()
    print(f"gamma-GLM известный ответ: max |Δb| {dg:.4f}")
    assert dg < 0.02
    base = [f.assign(F=f["G"]) for f in dev57]
    pd.set_option("display.width", 250)

    D0 = decomposition(data, dev57)
    D0.to_csv(OUT / "T19_RAZLOZHENIE.csv", index=False, float_format="%.6g")
    print(D0[["ряд", "М17 тест 2019", "вклад головы", "вклад хвоста MTLR", "вклад хвоста прочих"]].to_string(index=False))
    print(D0["примечание"].iloc[-1])
    YO = V.year_oracle(dev57, "G")
    YO.to_csv(OUT / "UROVEN_GODA_DEV.csv", index=False, float_format="%.6g")
    print("↺ оракул уровня по году dev (H5-7.SREZ, описательно):")
    print(YO.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    rows = []
    for name, fn in [("H5-60 Йенсен по бумаге (n0 = 252)", lambda fr: V.kl1_stock(fr)),
                     ("H5-60 уст.: без усадки (n0 = 0)", lambda fr: V.kl1_stock(fr, 0.0)),
                     ("H5-60 уст.: КЛ4 (среднее RV/f по бумаге)", V.kl4),
                     ("H5-60 контроль: v соседней бумаги", lambda fr: V.kl1_stock(fr, shift=1))]:
        rows.append(row(name, base, [b.assign(G=V.slice57(fr, fn(fr))) for b, fr in zip(base, dev)]))
    h1 = V.h1_series()
    for name, sh, mode in [("H5-61 h1 в h5, a = ½", 0, "half"), ("H5-61 h1 в h5, a PIT", 0, "pit"), ("H5-61 контроль: h1 соседней бумаги, a = ½", 1, "half")]:
        cand, acov, amean = [], [], []
        for b, fr, s in zip(base, dev, K.SEEDS):
            l1 = V.attach_h1(fr, h1[s], sh)
            acov.append(float(np.isfinite(l1).mean()))
            cs = V.mix_cands(fr, l1)
            if mode == "half":
                F = cs[0.5]
            else:
                F, a = V.mix_pit(fr, cs)
                amean.append(float(a.mean()))
            cand.append(b.assign(G=V.slice57(fr, F)))
        r = row(name, base, cand)
        r["доля строк с h1"] = float(np.mean(acov))
        r["ср. a PIT"] = float(np.mean(amean)) if amean else 0.5
        rows.append(r)
    ST = pd.DataFrame(rows)
    ST.to_csv(OUT / "STUPENI.csv", index=False, float_format="%.6g")
    print(ST[SHOW + ["лет лучше из 5", "худший год, %"]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(ST[["строка", "зерно 42, %", "зерно 43, %", "зерно 44, %", "доля строк с h1", "ср. a PIT"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    HR = har_rows(data, dev[0][["date", "ticker", "rv", "tp"]])
    HR.to_csv(OUT / "ZAMENITELI.csv", index=False, float_format="%.6g")
    print(HR[[c for c in SHOW if c in HR]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    reads = sorted(set(K.READS))
    bad = [p for p in reads if any(x in p for x in ("_add_", ".full.", "/vorota/", "/srav/", "ITOG_", "/proverka/"))]
    print(f"reads h5lib: {len(reads)} файлов ({', '.join(Path(p).name for p in reads)}); запрещённых {len(bad)}; "
          f"h1 — lgbm_h1f.devcmp.saved_dev (h1a/BOTH.s*, h1b/BOTHTR.s*, BOTHTR.es.s*)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
