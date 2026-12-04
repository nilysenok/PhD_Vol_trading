"""В12-H5R2: диагностика одной командой. `--all` пишет diag/*.csv; `--check-base|-order|-guard|-reads|-leak|-nest|-tables|-frozen|-cards` — гейты GATES.md.

Слои уровня по бумаге над GF175 (h5): H5-6 пол, H5-7 срез, H5-8 срез → пол, H5-9.22 / H5-9.66 память всплеска; H5-6r — справочно (пол до КЛ1).
Только строки t⁺ ≤ 2021-12-31 (dev) и ряды теста 2019 отдельного прогона; обучений нет. План и правило приёма — PORYADOK.md (до счёта).
"""
from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2lib as R  # noqa: E402
import r2score as S  # noqa: E402
from r2lib import K, Ly  # noqa: E402
from models_v2.gl3v.kal import pit as KP  # noqa: E402

OUT = Path(__file__).resolve().parent
PLAN = OUT.parent / "PORYADOK.md"
FMT = "%.6g"
MT_FROM, MT_TO = pd.Timestamp("2019-12-24"), pd.Timestamp("2019-12-30")
TEST_PARTS = ("тест: вклад головы", "тест: вклад хвоста MTLR", "тест: вклад хвоста прочих")
BOOST = 1000.0  # порча RV после X0 в проверке утечки (×10 не сдвигало выбор по сетке у мутанта закрытия — проверка была нечувствительна)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp() -> None:
    now = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    p = OUT / "RUN.csv"
    first = pd.read_csv(p)["первый запуск"].iloc[0] if p.exists() else now
    pd.DataFrame([{"первый запуск": first, "последний запуск": now, "sha256 PORYADOK.md": sha(PLAN)}]).to_csv(p, index=False)


def mtlr_rows(frames: list, par: list, name: str, ряд: str) -> list:
    """MTLR, d 24–30.12.2019: прогноз, якорь, параметр, G, множитель, факт, потери (средние по зёрнам)."""
    out = []
    f0 = frames[0]
    m = ((f0["ticker"] == "MTLR") & (f0["date"] >= MT_FROM) & (f0["date"] <= MT_TO)).to_numpy()
    for i in np.flatnonzero(m):
        F = np.array([f["F"].iloc[i] for f in frames])
        G = np.array([f["G"].iloc[i] for f in frames])
        rv = float(f0["rv"].iloc[i])
        r = {"ступень": name, "ряд": ряд, "d": f0["date"].iloc[i].date(), "t⁺": pd.Timestamp(f0["tp"].iloc[i]).date(), "RV t⁺": rv,
             "F (ср. зёрен)": F.mean(), "G (ср. зёрен)": G.mean(), "множитель G/F": float(np.mean(G / F)),
             "RV/F": rv / F.mean(), "QLIKE F": float(np.mean(K.qlike(rv, F))), "QLIKE G": float(np.mean(K.qlike(rv, G)))}
        for a in R.ANCHOR_OF[name]:
            r[f"якорь {a}"] = float(f0[a].iloc[i])
        for k in par[0]:
            r[f"параметр {k}"] = float(np.mean([p[k][i] for p in par]))
        out.append(r)
    return out


def kalibr(frames: list, par: list, name: str) -> dict:
    """Пол над калиброванным F против того же пола над сырым f: где пол срабатывает и что с ошибкой e = ln(RV/·)."""
    F = np.concatenate([f["F"].to_numpy() for f in frames])
    f = np.concatenate([f["f"].to_numpy() for f in frames])
    G = np.concatenate([f["G"].to_numpy() for f in frames])
    rv = np.concatenate([f["rv"].to_numpy() for f in frames])
    g = np.concatenate([f["g504"].to_numpy() for f in frames])
    k = np.concatenate([p["p1"] for p in par])
    ok = rv > 0
    ch = (G != F) & ok
    e = np.log(np.where(ok, rv, 1.0))
    return {"ступень": name, "ср. множитель КЛ1 F/f": float(np.exp(np.mean(np.log(F / f)))), "ср. κ": float(k.mean()),
            "доля строк κ·g504 > F (пол над F)": float((k * np.nan_to_num(g) > F)[ok].mean()),
            "доля строк κ·g504 > f (тот же κ над сырым f)": float((k * np.nan_to_num(g) > f)[ok].mean()),
            "ср. e всех строк, база": float((e - np.log(F))[ok].mean()), "ср. e всех строк, слой": float((e - np.log(G))[ok].mean()),
            "ср. e изменённых, база": float((e - np.log(F))[ch].mean()) if ch.any() else np.nan,
            "ср. e изменённых, слой": float((e - np.log(G))[ch].mean()) if ch.any() else np.nan,
            "ср. QLIKE изменённых, база": float(K.qlike(rv[ch], F[ch]).mean()) if ch.any() else np.nan,
            "ср. QLIKE изменённых, слой": float(K.qlike(rv[ch], G[ch]).mean()) if ch.any() else np.nan}


def base_line(D: dict) -> dict:
    Ld = K.losses(D["dev"], "F")
    t = S.test_m17(D["fz"], "F")
    return {"М17 dev GF175": K.m17(Ld), "ref dev": K.REF_DEV, "ref тест": K.REF_T19, "КЛ1 заморожен": " / ".join(f"{c:.4f}" for c in D["c_frozen"])} | t


def test_row(t: dict, tb: dict) -> dict:
    """Тест 2019: числа ступени и сколько М17 снято головой, хвостом MTLR и хвостом прочих бумаг (база минус ступень)."""
    return t | {f"тест: снято, {k.split('вклад ')[1]}": tb[k] - t[k] for k in TEST_PARTS} | {"тест: снято всего": tb["тест 2019 заморожен"] - t["тест 2019 заморожен"]}


def run_all() -> None:
    stamp()
    D = R.load()
    b = base_line(D)
    print(f"М17 dev GF175 {b['М17 dev GF175']:.6f} (ref {K.REF_DEV:.10f}); тест 2019 заморожен {b['тест 2019 заморожен']:.6f} (ref {K.REF_T19}); "
          f"вклад хвоста {b['тест: вклад хвоста']:.4f}; КЛ1 заморожен {b['КЛ1 заморожен']}")
    pd.DataFrame([b]).to_csv(OUT / "BAZA.csv", index=False, float_format="%.10g")
    rows, ctrl, neigh, years, mt, kal, tick = [], [], [], [], [], [], []
    for name, fn in R.STAGES.items():
        G, par = R.run_frames(D["dev"], fn)
        m = S.metrics(D["dev"], G)
        ce = {}
        for cn, cf in R.CONTROLS[name].items():
            ce[cn] = S.metrics(D["dev"], R.run_frames(D["dev"], cf)[0])["эффект dev, %"]
            ctrl.append({"ступень": name, "контроль": cn, "эффект dev, %": ce[cn], "половина эффекта ступени, %": S.HALF * m["эффект dev, %"]})
        cond = S.conditions(m, list(ce.values()))
        v = S.verdict(cond)
        Gz, parz = R.run_frames(D["fz"], fn, frozen=True)
        rows.append({"ступень": name, "вид": "гипотеза"} | m | {f"контроль {k}, %": x for k, x in ce.items()} | {k: ("да" if x else "нет") for k, x in cond.items()}
                    | {"вердикт": v, "тест 2019 статус": "принятая" if v == "принята" else "справочно, не гипотеза"} | test_row(S.test_m17(Gz), b)
                    | {f"тест: параметр {k}": float(np.mean([p[k][(z["part"] == "test").to_numpy()].mean() for p, z in zip(parz, D["fz"])])) for k in parz[0]})
        years.append(S.by_year(D["dev"], G, par, name))
        tick.append(S.tickers(D["dev"], G, name))
        mt += mtlr_rows(G, par, name, "dev (PIT)") + mtlr_rows(Gz, parz, name, "тест 2019 (заморожен)")
        if name == "H5-6":
            kal.append(kalibr(G, par, name))
        for nn, nf in R.NEIGH.get(name, {}).items():
            neigh.append({"ступень": name, "якоря": nn} | S.metrics(D["dev"], R.run_frames(D["dev"], nf)[0]))
    G, par = R.run_r(D["dev"])
    m = S.metrics(D["dev"], G)
    Gz, parz = R.run_r(D["fz"], frozen=True)
    rows.append({"ступень": "H5-6r", "вид": "справочно (пол до КЛ1)"} | m | {"вердикт": "справочно", "тест 2019 статус": "справочно, не гипотеза"}
                | test_row(S.test_m17(Gz), b))
    years.append(S.by_year(D["dev"], G, par, "H5-6r"))
    tick.append(S.tickers(D["dev"], G, "H5-6r"))
    mt += mtlr_rows(G, par, "H5-6r", "dev (PIT)") + mtlr_rows(Gz, parz, "H5-6r", "тест 2019 (заморожен)")
    kal.append(kalibr(G, par, "H5-6r"))
    pd.DataFrame(rows).to_csv(OUT / "STUPENI.csv", index=False, float_format=FMT)
    pd.DataFrame(ctrl).to_csv(OUT / "KONTROLI.csv", index=False, float_format=FMT)
    pd.DataFrame(neigh).to_csv(OUT / "SOSEDI.csv", index=False, float_format=FMT)
    pd.concat(years).to_csv(OUT / "GODY_RISK.csv", index=False, float_format=FMT)
    pd.concat(tick).to_csv(OUT / "BUMAGI.csv", index=False, float_format=FMT)
    pd.DataFrame(mt).to_csv(OUT / "MTLR_DEK2019.csv", index=False, float_format=FMT)
    pd.DataFrame(kal).to_csv(OUT / "KALIBR.csv", index=False, float_format=FMT)
    pd.DataFrame({"path": sorted(set(K.READS))}).to_csv(OUT / "READS.csv", index=False)
    for r in rows:
        print(f"{r['ступень']}: эффект dev {r['эффект dev, %']:+.3f} %, без хвоста {r['эффект без хвоста 2019, %']:+.3f} %, без MTLR {r['эффект без MTLR, %']:+.3f} %; "
              f"{r['вердикт']}; тест 2019 {r['тест 2019 заморожен']:.6f} (снято головой {r['тест: снято, головы']:.4f}, хвостом MTLR {r['тест: снято, хвоста MTLR']:.4f}, "
              f"хвостом прочих {r['тест: снято, хвоста прочих']:.4f})")


# ---- гейты ---------------------------------------------------------------------------------------------------------------------------------
ALLOWED = (str(K.FEATURES_DISS),) + tuple(str(K.DEV).format(s=s) for s in K.SEEDS) + tuple(str(K.T19).format(s=s) for s in K.SEEDS)
BAD = re.compile(r"_add_|\.full\.|_full|/vorota/|ITOG_YEARS|ITOG_SUMMARY|/srav/|fwd|OTL|PROTOKOL_OTLOZH|ZHURNAL|/proverka/|gipotezy_h5_r3")
CARD_NEED = ("## Механизм", "## Что меняется в коде", "## Ожидаемый эффект на dev", "## Отличие от ближайшей", "## Критерий успеха", "## Критерий остановки",
             "## Число обучений", "## Проверки утечек", "## Пометка о full")
CARDS = {"H5-6.md": ("H5-6",), "H5-7.md": ("H5-7",), "H5-8.md": ("H5-8",), "H5-9.md": ("H5-9.22", "H5-9.66")}


def _fmt(v: float) -> str:
    return f"{v:+.2f}".replace(".", ",").replace("-", "−")


def corrupt(D: dict, X0: pd.Timestamp, lead: int = 0) -> tuple:
    """Зерно 42: (исходный кадр, кадр с RV × BOOST после X0 — в панели и в цели; F пересчитан КЛ1 PIT; якоря заново)."""
    P2 = D["P"].assign(rv=np.where(D["P"]["date"] > X0, D["P"]["rv"] * BOOST, D["P"]["rv"]))
    keep = ["date", "ticker", "rv", "f", "tp"]
    f0 = D["dev"][0][keep]
    f2 = f0.assign(rv=np.where(pd.to_datetime(f0["tp"]) > X0, f0["rv"] * BOOST, f0["rv"]))
    out = []
    for fr, P in ((f0, D["P"]), (f2, P2)):
        fr = fr.assign(F=fr["f"].to_numpy(float) * KP.factor(fr[keep], "KL1"))
        out.append(R.attach(fr, R.anchor_frame(P, lead=lead)))
    return out


def check(a: str) -> int:
    if a == "--check-order":
        run = pd.read_csv(OUT / "RUN.csv").iloc[0]
        t_plan = datetime.strptime(re.search(r"по `date`: (\d\d\.\d\d\.\d{4} \d\d:\d\d:\d\d)", PLAN.read_text()).group(1), "%d.%m.%Y %H:%M:%S")
        t_run = datetime.strptime(run["первый запуск"], "%d.%m.%Y %H:%M:%S")
        ok = t_plan < t_run and run["sha256 PORYADOK.md"] == sha(PLAN)
        print(f"время плана {t_plan} < время первого запуска --all {t_run}; sha256 PORYADOK.md при запуске = текущему: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-reads":
        r = pd.read_csv(OUT / "READS.csv")["path"].tolist()
        bad = [p for p in r if p not in ALLOWED or BAD.search(p)]
        print(f"чтений {len(r)}, все в списке разрешённых: {'ok' if not bad else bad}; запрещённых — {sum(bool(BAD.search(p)) for p in r)}")
        return 0 if not bad else 1
    if a == "--check-tables":
        st, kc, so = (pd.read_csv(OUT / f) for f in ("STUPENI.csv", "KONTROLI.csv", "SOSEDI.csv"))
        hyp = st[st["вид"] == "гипотеза"]
        conds = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)"]
        ok = (len(hyp) == 5 and (st["вид"] != "гипотеза").sum() == 1 and hyp[conds + ["вердикт"]].notna().all().all() and len(kc) == 11 and len(so) == 5
              and (OUT / "MTLR_DEK2019.csv").exists())
        print(f"STUPENI: гипотез {len(hyp)} (+{(st['вид'] != 'гипотеза').sum()} справочно), у каждой (i)…(vii) и вердикт; KONTROLI {len(kc)}; SOSEDI {len(so)}; "
              f"MTLR_DEK2019 есть: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-cards":
        st = pd.read_csv(OUT / "STUPENI.csv").set_index("ступень")
        miss, lack = [], []
        for c, ids in CARDS.items():
            p = OUT.parent / c
            txt = p.read_text() if p.exists() else ""
            miss += [(c, n) for n in CARD_NEED if n not in txt]
            if not all(_fmt(st.loc[i, "эффект dev, %"]) in txt for i in ids):
                lack.append(c)
        ok = not miss and not lack
        print(f"карточек {sum((OUT.parent / c).exists() for c in CARDS)}; у каждой 9 разделов: {'ok' if not miss else miss}; числа эффекта найдены в STUPENI.csv: {'ok' if not lack else lack}")
        return 0 if ok else 1
    D = R.load()
    if a == "--check-base":
        b = base_line(D)
        ok = abs(b["М17 dev GF175"] - K.REF_DEV) <= 1e-9 and abs(b["тест 2019 заморожен"] - K.REF_T19) <= 1e-6
        print(f"М17 dev GF175 {b['М17 dev GF175']:.6f} (ref {K.REF_DEV:.10f}, |Δ| {abs(b['М17 dev GF175'] - K.REF_DEV):.1e}); тест 2019 заморожен "
              f"{b['тест 2019 заморожен']:.6f} (|Δ| к T19.csv {abs(b['тест 2019 заморожен'] - K.REF_T19):.1e}): {'ok' if ok else 'РАСХОЖДЕНИЕ'}")
        return 0 if ok else 1
    if a == "--check-guard":
        mx = max(pd.to_datetime(f["tp"]).max() for f in D["dev"])
        try:
            R.run_frames([D["dev"][0].tail(200).assign(tp=pd.Timestamp("2022-01-03"))], R.STAGES["H5-6"])
            caught = False
        except K.Leak:
            caught = True
        print(f"отказ на строке t⁺ > 2021-12-31: {'ok' if caught else 'НЕТ'}; max t⁺ dev {mx.date()} ≤ 2021-12-31: {'ok' if mx <= K.CUT else 'НЕТ'}")
        return 0 if caught and mx <= K.CUT else 1
    if a == "--check-leak":
        X0 = pd.Timestamp("2019-06-28")
        res = {}
        for mode, lead, cbd in (("реальный код", 0, False), ("мутант якоря (+1 день)", 1, False), ("мутант закрытия (по d)", 0, True)):
            a0, a2 = corrupt(D, X0, lead)
            m = (a0["date"] <= X0).to_numpy()
            dl = {n: float(np.abs(R.run_frames([a0], f, close_by_d=cbd)[0][0]["G"].to_numpy()[m] - R.run_frames([a2], f, close_by_d=cbd)[0][0]["G"].to_numpy()[m]).max())
                  for n, f in R.STAGES.items()}
            if not cbd and not lead:
                dl["H5-6r"] = float(np.abs(R.run_r([a0])[0][0]["G"].to_numpy()[m] - R.run_r([a2])[0][0]["G"].to_numpy()[m]).max())
            res[mode] = dl
            print(f"{mode}: max |Δ G| строк d ≤ {X0.date()} — " + "; ".join(f"{n} {v:.2e}" for n, v in dl.items()))
        ok = all(v == 0.0 for v in res["реальный код"].values()) and max(res["мутант якоря (+1 день)"].values()) > 0 and max(res["мутант закрытия (по d)"].values()) > 0
        print(f"реальный код: max |Δ| = 0 для всех ступеней; мутант якоря: Δ > 0; мутант закрытия: Δ > 0: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-nest":
        w0 = early = mk = 0.0
        for fr in D["dev"]:
            F, cx = fr["F"].to_numpy(float), R.Cx(fr)
            w0 = max(w0, np.abs(Ly.floor(F, 0.0, fr["g504"].to_numpy()) - F).max(), np.abs(Ly.xs(F, np.log(fr["m252"].to_numpy()), 0.0, cx.dt) - F).max(),
                     np.abs(Ly.floor(F, 0.0, fr["mx22"].to_numpy()) - F).max(),
                     np.abs(fr["f"].to_numpy() * KP.factor(fr[["date", "ticker", "rv", "f", "tp"]], "KL1") - F).max())
            e = cx.npairs < Ly.MINP
            for n, f in R.STAGES.items():
                G = f(cx, fr, F)[0]
                early = max(early, float(np.abs(G[e] - F[e]).max()))
                if n == "H5-7":
                    d = (np.bincount(cx.dt.codes, np.log(G)) - np.bincount(cx.dt.codes, np.log(F))) / np.bincount(cx.dt.codes)
                    mk = max(mk, float(np.abs(d).max()))
            early = max(early, float(np.abs(R.floor_before_kl1(cx, fr)[0][e] - F[e]).max()))
        ok = w0 == 0.0 and early == 0.0 and mk <= 1e-12
        print(f"вложение {w0:.1e}; ранние строки ({int(e.sum())}) {early:.1e}; рыночная часть {mk:.1e} ≤ 1e-12: {'ok' if ok else 'НЕТ'}")
        return 0 if ok else 1
    if a == "--check-frozen":
        bad = []
        for n, f in list(R.STAGES.items()) + [("H5-6r", None)]:
            Gz, parz = R.run_frames(D["fz"], f, frozen=True) if f else R.run_r(D["fz"], frozen=True)
            for z, p in zip(D["fz"], parz):
                t = (z["part"] == "test").to_numpy()
                cx = R.Cx(z, frozen=True)
                n_star = int(((pd.to_datetime(z["tp"]) <= K.D_STAR) & (z["rv"] > 0)).sum())
                if not (np.ptp(cx.npairs[t]) == 0 and cx.npairs[t][0] == n_star):
                    bad.append((n, "пары"))
                if any(np.ptp(v[t]) != 0 for v in p.values()):
                    bad.append((n, "параметр"))
        print(f"параметры 2019 постоянны и равны значению на 2018-12-31; закрытых пар у строк 2019 = на 2018-12-31: {'ok' if not bad else bad}")
        return 0 if not bad else 1
    print("использование: --all | --check-base | --check-order | --check-guard | --check-reads | --check-leak | --check-nest | --check-tables | --check-frozen | --check-cards",
          file=sys.stderr)
    return 2


def main(argv: list) -> int:
    a = argv[0] if argv else "--all"
    if a == "--all":
        run_all()
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
