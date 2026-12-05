"""В17-H5T: одна команда. `--diag` (база первой строкой + диагностика признаков), `--layers` (слои H5-30… по карточкам), `--t19` (тест 2019
только у принятых), `--mtlr` (MTLR 24–30.12.2019, после вердикта); `--check-*` — гейты GATES.md. Обучений нет; только t⁺ ≤ 2021-12-31.
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "gipotezy_h5_r2" / "diag"))
sys.path.insert(0, str(OUT))
import r2lib as R  # noqa: E402,F401
import r2score as S  # noqa: E402
from r2lib import K  # noqa: E402
import r8feat as FT  # noqa: E402
import r8lib as L8  # noqa: E402
import r8diag as DG  # noqa: E402

PLAN = OUT.parent / "PORYADOK.md"
RUN = OUT / "RUN.csv"
FMT = "%.6g"
REF = {"М17 dev GF175": 0.3693627561804216, "М17 dev H5-7": 0.361472, "тест GF175": 0.404545, "тест H5-7": 0.386889}
TOL = 5e-7
MT_FROM, MT_TO = pd.Timestamp("2019-12-24"), pd.Timestamp("2019-12-30")
FACT = "## Факт (после счёта)"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def layer_cards() -> list:
    return sorted(list(OUT.parent.glob("H5-3*.md")) + list(OUT.parent.glob("H5-4*.md")))


def cards_sha() -> str:
    """sha256 текста карточек слоёв до раздела «Факт (после счёта)» — то, что записано до счёта."""
    h = hashlib.sha256()
    for p in layer_cards():
        h.update(p.name.encode() + p.read_text().split(FACT)[0].encode())
    return h.hexdigest()


def now() -> str:
    return datetime.now().strftime("%d.%m.%Y %H:%M:%S")


def stamp(key: str, extra: dict | None = None) -> None:
    """RUN.csv: время первого запуска ключа не перезаписывается; последний — обновляется."""
    r = pd.read_csv(RUN).iloc[0].to_dict() if RUN.exists() else {}
    if pd.isna(r.get("первый " + key, np.nan)):
        r["первый " + key] = now()
        for k, v in (extra or {}).items():
            r[k] = v
    r["последний " + key] = now()
    pd.DataFrame([r]).to_csv(RUN, index=False)


def run_info() -> dict:
    return pd.read_csv(RUN).iloc[0].to_dict()


def load() -> dict:
    D = R.load()
    D["G7"], D["G7z"] = L8.h57(D)
    Z = FT.build()
    D["Z"] = Z
    zc = [c for c in Z.columns if c.startswith(("zt_", "zn_", "zs_"))]
    D["B"] = L8.base_frames(D["G7"], Z[["date", "ticker"] + zc])
    D["Bz"] = L8.base_frames(D["G7z"], Z[["date", "ticker"] + zc])
    return D


def base_line(D: dict) -> dict:
    t0, t7 = S.test_m17(D["fz"], "F"), S.test_m17(D["G7z"], "G")
    return {"М17 dev GF175": K.m17(K.losses(D["dev"], "F")), "М17 dev H5-7": K.m17(K.losses(D["G7"], "G")),
            "тест GF175": t0["тест 2019 заморожен"], "тест H5-7": t7["тест 2019 заморожен"],
            "тест H5-7: вклад хвоста MTLR": t7["тест: вклад хвоста MTLR"], "тест H5-7: вклад хвоста прочих": t7["тест: вклад хвоста прочих"],
            "тест H5-7: вклад головы": t7["тест: вклад головы"]}


def print_base(b: dict) -> bool:
    ok = all(abs(b[k] - v) <= TOL for k, v in REF.items())
    print("ИЗВЕСТНЫЙ ОТВЕТ: " + "; ".join(f"{k} {b[k]:.6f} (ref {v:.6f}, |Δ| {abs(b[k] - v):.1e})" for k, v in REF.items()) + f": {'ok' if ok else 'РАСХОЖДЕНИЕ'}")
    return ok


def save_reads() -> None:
    old = pd.read_csv(OUT / "READS.csv")["path"].tolist() if (OUT / "READS.csv").exists() else []
    pd.DataFrame({"path": sorted(set(old) | set(K.READS))}).to_csv(OUT / "READS.csv", index=False)


# ---- диагностика ---------------------------------------------------------------------------------------------------------------------------
def run_diag() -> None:
    stamp("--diag", {"sha256 PORYADOK.md": sha(PLAN)})
    D = load()
    b = base_line(D)
    if not print_base(b):
        sys.exit("стоп: база не воспроизведена")
    pd.DataFrame([b]).to_csv(OUT / "BAZA.csv", index=False, float_format="%.10g")
    M = DG.frame(D["G7"], D["Z"])
    T, Q = DG.diag_features(M, D["Z"])
    T.to_csv(OUT / "PRIZNAKI.csv", index=False, float_format=FMT)
    Q.to_csv(OUT / "KVINTILI.csv", index=False, float_format=FMT)
    A, C = DG.diag_tickers(M)
    A.to_csv(OUT / "BUMAGI_GODY.csv", index=False, float_format=FMT)
    C.to_csv(OUT / "BUMAGI_KORR.csv", index=False, float_format=FMT)
    save_reads()
    for _, r in T.iterrows():
        print(f"{r['признак']:7s} наклон {r['наклон']:+.4f} t {r['t (кластеры 22)']:+.2f} лет {r['лет со знаком общего']} p Холм {r['p Холм (13)']:.3f}; "
              f"худшие в {r['рисковый квинтиль']} {r['доля худших в рисковом']:.3f} / вне 2020-02…04 {r['доля худших в рисковом (вне 2020-02…04)']:.3f}; "
              f"устойчивая: {r['устойчивая связь']}")
    print(C.to_string(index=False))


# ---- слои ---------------------------------------------------------------------------------------------------------------------------------
def layer_specs() -> list:
    """(id, вид, столбцы, контроли) по правилу PORYADOK.md: H5-30, H5-31 всегда; H5-32… — признаки с устойчивой связью; общий — если их ≥ 2."""
    T = pd.read_csv(OUT / "PRIZNAKI.csv")
    st = T.loc[T["устойчивая связь"], "признак"].tolist()
    sp = [("H5-30", "tick", None, {"чужая бумага": {"neighbor": True}, "сдвиг 252": {"lag": 12}}),
          ("H5-31", "group", None, {"чужая бумага": {"neighbor": True}, "сдвиг 252": {"lag": 12}})]
    for i, c in enumerate(st):
        sp.append((f"H5-{32 + i}", "feat", [f"zt_{c}"], {"чужая бумага": {"cols": [f"zn_{c}"]}, "сдвиг 252": {"cols": [f"zs_{c}"]}}))
    if len(st) >= 2:
        sp.append((f"H5-{32 + len(st)}", "feat", [f"zt_{c}" for c in st],
                   {"чужая бумага": {"cols": [f"zn_{c}" for c in st]}, "сдвиг 252": {"cols": [f"zs_{c}" for c in st]}}))
    return sp


def _run(frames: list, kind: str, c0, **kw) -> tuple:
    """Слой kind над кадрами; kw["cols"] (контроль признака) заменяет столбцы c0."""
    kw = dict(kw)
    cols = kw.pop("cols", c0)
    return L8.run(frames, kind, cols, **kw)


def _par(par: list, kind: str, cols) -> list:
    if kind == "feat":
        return [{f"b {c[3:]}": p[:, j] for j, c in enumerate(cols)} for p in par]
    return [{"c": p} for p in par]


def drift(cand: list) -> float:
    out = 0.0
    for c in cand:
        d = np.log(c["G"].to_numpy() / c["F"].to_numpy())
        code = np.unique(c["date"].to_numpy(), return_inverse=True)[1]
        out = max(out, float(np.abs(np.bincount(code, d) / np.bincount(code)).max()))
    return out


def run_layers() -> None:
    sp = layer_specs()
    names = [p.stem for p in layer_cards()]
    if names != [s[0] for s in sp]:
        sys.exit(f"стоп: карточки {names} ≠ слоям по правилу {[s[0] for s in sp]} — слои не считаются до карточек")
    stamp("--layers", {"sha256 карточек до счёта": cards_sha()})
    D = load()
    print_base(base_line(D))
    rows, ctrl, years, tick = [], [], [], []
    Lb = K.losses(D["B"], "F")
    keep = ~((pd.to_datetime(Lb["tp"]) >= DG.EX_FROM) & (pd.to_datetime(Lb["tp"]) <= DG.EX_TO)).to_numpy()
    for lid, kind, cols, cdef in sp:
        G, par = _run(D["B"], kind, cols)
        m = S.metrics(D["B"], G)
        ce = {}
        for cn, kw in cdef.items():
            ce[cn] = S.metrics(D["B"], _run(D["B"], kind, cols, **kw)[0])["эффект dev, %"]
            ctrl.append({"слой": lid, "контроль": cn, "эффект dev, %": ce[cn], "половина эффекта слоя, %": S.HALF * m["эффект dev, %"]})
        cond = S.conditions(m, list(ce.values()))
        Lc = K.losses(G, "G")
        rows.append({"слой": lid, "вид": kind, "признаки": " ".join(c[3:] for c in cols) if cols else ("бумага" if kind == "tick" else "группа")} | m
                    | {"эффект вне 2020-02…04, %": S.eff(K.m17(Lc[keep]), K.m17(Lb[keep]))}
                    | {f"контроль {k}, %": v for k, v in ce.items()} | {k: ("да" if v else "нет") for k, v in cond.items()}
                    | {"вердикт": S.verdict(cond), "дрейф уровня даты": drift(G)})
        years.append(S.by_year(D["B"], G, _par(par, kind, cols), lid))
        tick.append(S.tickers(D["B"], G, lid))
    T = pd.DataFrame(rows)
    T["p DM Холм (на число слоёв)"] = DG.holm(T["p DM"].to_numpy())
    T.to_csv(OUT / "SLOI.csv", index=False, float_format=FMT)
    stamp("вердикт")
    pd.DataFrame(ctrl).to_csv(OUT / "KONTROLI.csv", index=False, float_format=FMT)
    pd.concat(years).to_csv(OUT / "GODY_RISK.csv", index=False, float_format=FMT)
    pd.concat(tick).to_csv(OUT / "BUMAGI.csv", index=False, float_format=FMT)
    save_reads()
    for r in rows:
        print(f"{r['слой']} ({r['признаки']}): эффект {r['эффект dev, %']:+.3f} %, лет {r['лет лучше из 5']} худший {r['худший год, %']:+.2f}, бумаг {r['бумаг лучше из 17']}, "
              f"p DM {r['p DM']:.3f}, зёрна {r['зерно 42, %']:+.2f}/{r['зерно 43, %']:+.2f}/{r['зерно 44, %']:+.2f}, без хвоста {r['эффект без хвоста 2019, %']:+.3f}, "
              f"без MTLR {r['эффект без MTLR, %']:+.3f}, только MTLR {r['эффект только MTLR, %']:+.2f}, вне 2020-02…04 {r['эффект вне 2020-02…04, %']:+.3f}, "
              f"контроли {r['контроль чужая бумага, %']:+.3f}/{r['контроль сдвиг 252, %']:+.3f}; {r['вердикт']}")


def run_t19() -> None:
    T = pd.read_csv(OUT / "SLOI.csv")
    acc = T[T["вердикт"] == "принята"]
    rows = []
    if len(acc):
        D = load()
        b = base_line(D)
        spec = {s[0]: s for s in layer_specs()}
        for lid in acc["слой"]:
            _, kind, cols, _ = spec[lid]
            Gz, parz = _run(D["Bz"], kind, cols, frozen=True)
            t = S.test_m17(Gz, "G")
            test = (D["Bz"][0]["part"] == "test").to_numpy()
            const = all(np.ptp(np.asarray(p)[test], axis=0).max() == 0 for p in parz)
            rows.append({"слой": lid} | t | {"снято к H5-7": b["тест H5-7"] - t["тест 2019 заморожен"],
                                            "снято хвостом MTLR": b["тест H5-7: вклад хвоста MTLR"] - t["тест: вклад хвоста MTLR"],
                                            "параметры строк 2019 постоянны": const})
        save_reads()
    stamp("--t19")
    pd.DataFrame(rows, columns=None if rows else ["слой", "тест 2019 заморожен"]).to_csv(OUT / "T19.csv", index=False, float_format="%.6g")
    print(f"принятых {len(acc)}; тест 2019 посчитан у {len(rows)}" + "".join(f"; {r['слой']} {r['тест 2019 заморожен']:.6f}" for r in rows))


def run_mtlr() -> None:
    info = run_info()
    if pd.isna(info.get("первый --t19", np.nan)):
        sys.exit("стоп: описание MTLR — только после вердикта и теста 2019")
    D = load()
    Z = D["Z"]
    rows = []
    m = (Z["ticker"] == "MTLR") & (Z["date"] >= MT_FROM) & (Z["date"] <= MT_TO)
    Q = Z[(Z["date"] >= DG.Q_FROM) & (Z["date"] <= DG.Q_TO)]
    for _, r in Z[m].iterrows():
        x = {"d": r["date"].date()}
        day = Z[Z["date"] == r["date"]]
        for c in FT.NAMES:
            edges = np.quantile(Q["zt_" + c].dropna(), [0.2, 0.4, 0.6, 0.8])
            v = r["zt_" + c]
            x[c], x["z " + c], x["z̃ " + c] = r[c], r["z_" + c], v
            x["квинтиль " + c] = int(np.searchsorted(edges, v, side="right") + 1) if np.isfinite(v) else 0
            x["ранг z̃ сверху из 17 " + c] = int((day["zt_" + c] > v).sum() + 1) if np.isfinite(v) else 0
        rows.append(x)
    P = pd.DataFrame(rows)
    lay = []
    f0 = D["B"][0]
    mm = ((f0["ticker"] == "MTLR") & (f0["date"] >= MT_FROM) & (f0["date"] <= MT_TO)).to_numpy()
    for lid, kind, cols, _ in layer_specs():
        G, _ = _run(D["B"], kind, cols)
        for i in np.flatnonzero(mm):
            F = np.array([b["F"].iloc[i] for b in D["B"]])
            Gi = np.array([g["G"].iloc[i] for g in G])
            rv = float(f0["rv"].iloc[i])
            lay.append({"слой": lid, "d": f0["date"].iloc[i].date(), "t⁺": pd.Timestamp(f0["tp"].iloc[i]).date(), "RV t⁺": rv, "F H5-7": F.mean(),
                        "G слоя": Gi.mean(), "множитель G/F": float(np.mean(Gi / F)), "RV/F": rv / F.mean(),
                        "QLIKE F": float(np.mean(K.qlike(rv, F))), "QLIKE G": float(np.mean(K.qlike(rv, Gi)))})
    stamp("--mtlr")
    P.to_csv(OUT / "MTLR_DEK2019.csv", index=False, float_format=FMT)
    pd.DataFrame(lay).to_csv(OUT / "MTLR_DEK2019_SLOI.csv", index=False, float_format=FMT)
    save_reads()
    print(P[["d"] + [c for c in P.columns if c.startswith(("квинтиль ", "ранг "))]].T.to_string())
    print(pd.DataFrame(lay).groupby("слой")[["множитель G/F", "RV/F", "QLIKE F", "QLIKE G"]].mean().to_string())


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "--diag"
    if a == "--diag":
        run_diag()
    elif a == "--layers":
        run_layers()
    elif a == "--t19":
        run_t19()
    elif a == "--mtlr":
        run_mtlr()
    else:
        import r8check as CH
        sys.exit(CH.check(a, sys.modules[__name__]))
