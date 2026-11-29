"""VERIFY_S5, часть 2: (42) бутстрап, PIT, мутанты, скачок. Запуск: python3 -W ignore ver2.py (после ver.py)."""
import numpy as np
import pandas as pd

import ver as V

log = []


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.append(s)


Ld = pd.read_pickle(V.HERE / "L_dev.pkl")
Lf = pd.read_pickle(V.HERE / "L_full.pkl")

# --- (42): простая = мой ряд (a), точная = FINAL+KL1 (b); блок max(22, 2h) = 22; B = 2000; seed 2811
Ld["a"], Ld["b"] = Ld["mine"], Ld["exact"]
loss = 100 * (Ld.groupby("ticker")["a"].mean().mean() / Ld.groupby("ticker")["b"].mean().mean() - 1)
lam = V.boot(Ld, "a", "b", 2000, 2811, 22)
pr(f"(42) потеря {loss!r} %; p90 (seed 2811, B=2000) {np.percentile(lam, 90):.4f} %; p10 {np.percentile(lam, 10):.4f}")
ups = []
for s in range(1, 21):
    ups.append(np.percentile(V.boot(Ld, "a", "b", 2000, 7000 + s, 22), 90))
ups = np.array(ups)
pr(f"MC-шум p90: 20 seed, среднее {ups.mean():.4f}, sd {ups.std(ddof=1):.4f}, min {ups.min():.4f}, max {ups.max():.4f}")
big = V.boot(Ld, "a", "b", 20000, 99, 22)
pr(f"p90 при B=20000: {np.percentile(big, 90):.4f}; (a) loss<=0.5: {loss <= 0.5}; (b) upper<=1.0: {np.percentile(big, 90) <= 1.0}")
# автор: 0.8319423424852945; допуск = 3 sd
pr(f"автор upper90 0.8319423; |Δ| от моего seed2811 {abs(np.percentile(lam,90)-0.8319423424852945):.4f}; 3sd {3*ups.std(ddof=1):.4f}")
# контроль: R1+KL1 против exact тем же бутстрапом (автор 0.0854 / 0.6806)
r1 = V.read_series("T1/T1s4.R1.KL1.dev.h1.parquet")
L2 = V.loss_table([r1, V.EXACT_ if False else V.read_series("KAL/KAL.HARJ.KL1.dev.h1.parquet")], "dev", ["a", "b"])
L2 = L2[pd.MultiIndex.from_frame(L2[["date", "ticker"]]).isin(V.strict_keys("dev"))].reset_index(drop=True)
l2 = 100 * (L2.groupby("ticker")["a"].mean().mean() / L2.groupby("ticker")["b"].mean().mean() - 1)
pr(f"контроль R1+КЛ1: потеря {l2:.4f} (автор 0.0854), p90 {np.percentile(V.boot(L2,'a','b',2000,2811,22),90):.4f} (автор 0.6806)")

# --- PIT
dev = V.forecast("dev")
pan = V.panel("dev")
for a, g in dev.groupby("anchor"):
    pr(f"якорь {a}: годы теста {sorted(pd.to_datetime(g['date']).dt.year.unique())}, max t+ обучения {pd.Timestamp(g['max_tp_train'].iloc[0]).date()}, n_train {g['n_train'].iloc[0]}, s2 {g['s2'].iloc[0]:.6f}, gamma {g['gamma'].iloc[0]:.5f}, beta_wm {g['beta_wm'].iloc[0]:.5f}")
    assert pd.Timestamp(g["max_tp_train"].iloc[0]) <= pd.Timestamp(a - 1, 1, 4), "t+ обучения позже даты переобучения"
# порча целей с даты t >= 1.1.(a-1): прогнозы якоря не должны меняться
rng = np.random.default_rng(5)
bad = 0
for a in (2017, 2019, 2021):
    p2 = pan.copy()
    m = p2["date"] >= pd.Timestamp(a - 1, 1, 1)
    p2.loc[m, "y"] = p2.loc[m, "y"] * np.exp(rng.normal(0, 1, m.sum()))
    f2 = V.forecast("dev", pan=p2)
    sel = dev["anchor"] == a
    dd = np.abs(f2.loc[sel.values, "lnf"].to_numpy() - dev.loc[sel, "lnf"].to_numpy()).max()
    pr(f"PIT порча целей t>=1.1.{a-1}: max|Δ lnF| якоря {a} = {dd:.3e}")
    bad += dd > 1e-12
    # контроль чувствительности: порча целей на год раньше должна менять
    p3 = pan.copy()
    m3 = p3["date"] >= pd.Timestamp(a - 2, 1, 1)
    p3.loc[m3, "y"] = p3.loc[m3, "y"] * np.exp(rng.normal(0, 1, m3.sum()))
    f3 = V.forecast("dev", pan=p3)
    d3 = np.abs(f3.loc[sel.values, "lnf"].to_numpy() - dev.loc[sel, "lnf"].to_numpy()).max()
    pr(f"   контроль (порча с 1.1.{a-2}, обязана менять): {d3:.3e}")
    if a > 2017:
        bad += d3 < 1e-6
pr("PIT цели:", "ОК" if bad == 0 else f"НАРУШЕН {bad}")
# σ̂² только по обучающим остаткам: пересчёт s2 вручную на обучении якоря
for a in (2017, 2019, 2021):
    tr = pan[(pan["date"].dt.year <= a - 2) & pan["y"].notna() & pan["ok"]]
    X = V.cols(tr, "wm")
    yt = np.log(tr["y"].to_numpy() + V.EPS)
    b = V.ols(X, yt)
    r = yt - np.column_stack([X, np.ones(len(X))]) @ b
    pr(f"σ̂² якорь {a}: независимо {(r**2).sum()/(len(r)-4):.8f} / в ряду {dev.loc[dev['anchor']==a,'s2'].iloc[0]:.8f}")

# --- мутанты (dev): расхождение с рядом автора и (42)
auth = V.read_series("T1/T1s5.Z.K1E1.KL0.dev.h1.parquet")
keys = V.strict_keys("dev")


def stat(d, nm):
    m = d.merge(auth.rename(columns={"f": "fa"}), on=["date", "ticker"])
    dl = np.abs(np.log(m["f"]) - np.log(m["fa"])).max()
    L = V.loss_table([d, V.read_series("KAL/KAL.HARJ.KL1.dev.h1.parquet")], "dev", ["a", "b"])
    L = L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(keys)]
    q = L.groupby("ticker")["a"].mean().mean()
    qb = L.groupby("ticker")["b"].mean().mean()
    pr(f"мутант {nm}: max|ΔlnF| против автора {dl:.3e}; М17 dev {q:.6f}; потеря {100*(q/qb-1):.3f} %")


stat(dev, "честный")
stat(V.forecast("dev", s2_all=True), "σ̂² по всей выборке")
stat(V.forecast("dev", future=True), "переобучение с будущими парами")
stat(V.forecast("dev", mode="w_only"), "β_wm только на недельном (ln RV^w; без ln RV^m)")
stat(V.forecast("dev", mode="nojump"), "без скачка (HAR-RV)")

# --- скачок в модели (Ж-317 п. 2)
pr(f"ln J: sd {pan.loc[pan['ok'],'x_j'].std():.3f}, доля J<=1e-10 {(pan['jump']<=1e-10).mean():.3f}, min {pan['x_j'].min():.2f}, max {pan['x_j'].max():.2f}")
fu = V.forecast("full")
pr("γ̂ по якорям (full):", {int(a): round(float(g['gamma'].iloc[0]), 5) for a, g in fu.groupby("anchor")})
# вклад скачка: прогноз с γ=0 при тех же прочих коэффициентах отличается
(V.HERE / "ver2_log.txt").write_text("\n".join(log), encoding="utf-8")
