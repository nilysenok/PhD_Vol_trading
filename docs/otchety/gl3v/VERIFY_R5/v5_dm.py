"""G5: строки гибрида h1 в STAT/DM_TEKUSHCHIE.csv (family=main): М17, Δ %, DM (HLN), p1, Холм m=9, бутстрап (свой генератор, допуск — MC). Один процесс."""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/VERIFY_R5")
import vr5  # noqa: E402

R = vr5.ROOT
H = 1
B_BOOT, SEED = 9999, 2811


def rec_files(h, model):
    d = json.load(open(R + f"docs/otchety/gl3v/FIX/FIX_h{h}.json", encoding="utf-8"))
    v = next(x for x in d["versions"] if x["model"] == model and x.get("recommended"))
    kl, ser = v["kl"], list(v["series"])
    files = [p for p in ser if "/KAL/" in p and ".full." in p] if kl != "KL0" else []
    files = files or ([p for p in ser if f".{kl}." in p.split("/")[-1] and ".full." in p.split("/")[-1]] if kl != "KL0" else [])
    files = files or [p for p in ser if "/KAL/" not in p]
    return v["series_id"], kl, files


def losses(comp):
    return comp.set_index(["date", "ticker"])["Lmean"]


def dseries(La, Lb):
    """D_t = Σ_i (Lb − La)/(17 n_i) по датам; La, Lb — Series с индексом (date, ticker) на общих ключах."""
    x = pd.concat([La.rename("a"), Lb.rename("b")], axis=1, join="inner").reset_index()
    n = x.groupby("ticker")["a"].transform("size").to_numpy()
    x["d"] = (x["b"] - x["a"]) / (17 * n)
    assert x["ticker"].nunique() == 17
    return x.groupby("date")["d"].sum().sort_index().to_numpy(), x


def nw_hln(D, h):
    T = len(D)
    m = D.mean()
    u = D - m
    L = h - 1 + int(np.ceil(4 * (T / 100) ** (2 / 9)))
    lrv = u @ u / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (u[k:] @ u[:-k]) / T
    dm = m / np.sqrt(lrv / T)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return T, L, float(dm), float(hln), float(stats.t.sf(hln, T - 1))


def boot_p(D, h, B=B_BOOT, seed=SEED):
    """Стационарный циркулярный бутстрап Политиса–Романо: средняя длина блока max(22, 2h); p = (1 + #{D̄* − D̄ >= D̄})/(B + 1)."""
    rng = np.random.default_rng(seed)
    T = len(D)
    p_new = 1.0 / max(22, 2 * h)
    obs = D.mean()
    cnt = 0
    assert B % 1111 == 0  # 9999 = 9 x 1111
    for _ in range(B // 1111):
        nb = 1111
        newb = rng.random((nb, T)) < p_new
        newb[:, 0] = True
        starts = rng.integers(0, T, size=(nb, T))
        pos = np.where(newb, starts, 0)
        # индекс: на старте блока — start, далее +1 по модулю T
        idx = np.empty((nb, T), int)
        cur = pos[:, 0].copy()
        idx[:, 0] = cur
        for t in range(1, T):
            cur = np.where(newb[:, t], starts[:, t], (cur + 1) % T)
            idx[:, t] = cur
        means = D[idx].mean(axis=1)
        cnt += int(np.sum(means - obs >= obs))
    return cnt


def holm(ps, m):
    """Холм с объявленным m: p по возрастанию, (m − k)·p_(k) (k с 0), накопленный максимум, <= 1."""
    ok = [(i, p) for i, p in enumerate(ps) if p is not None and not np.isnan(p)]
    order = sorted(ok, key=lambda t: t[1])
    out = [None] * len(ps)
    run = 0.0
    for k, (i, p) in enumerate(order):
        run = max(run, min(1.0, (m - k) * p))
        out[i] = run
    return out


def main():
    ref = pd.read_csv(R + "docs/otchety/gl3v/STAT/DM_TEKUSHCHIE.csv")
    ref = ref[ref["family"] == "main"]
    hyb = vr5.hybrid_h1()
    hyb["Lmean"] = vr5.qlike(np.log(hyb["rv"].to_numpy(float)), hyb["lnF"].to_numpy(float))
    bases = {"HAR-J": "HAR-J", "LightGBM": "LightGBM", "XGBoost": "XGBoost"}
    dev = vr5.dev_keys(H)
    rows = []
    for win in ("dev", "full"):
        mine = {}
        for name, model in bases.items():
            sid, kl, files = rec_files(H, model)
            comp = vr5.component(files)
            Lb = losses(comp)
            La = losses(hyb)
            keys = Lb.index.intersection(La.index)
            if win == "dev":
                keys = keys.intersection(dev)
            Lb, La = Lb.loc[keys], La.loc[keys]
            D, x = dseries(La, Lb)
            m17a = float(x.groupby("ticker")["a"].mean().mean())
            m17b = float(x.groupby("ticker")["b"].mean().mean())
            T, L, dm, hln, p1 = nw_hln(D, H)
            cnt = boot_p(D, H)
            mine[name] = {"id": f"{sid} {kl}", "T": T, "L": L, "m17a": m17a, "m17b": m17b, "delta": 100 * (1 - m17a / m17b), "dm_hln": hln, "p1": p1,
                          "p_boot": (1 + cnt) / (B_BOOT + 1), "sumD_check": float(D.sum() - (m17b - m17a)), "rows": len(x)}
        # Холм m=9: h1 — свои p; h5, h22 — p из файла автора (ряды h5/h22 здесь не пересчитываются)
        r = ref[ref["window"] == win].sort_values("h")
        others = [(float(v) if pd.notna(v) else None) for v in r[r["h"] != 1]["p1"]]
        ordered = [mine["HAR-J"]["p1"], mine["LightGBM"]["p1"], mine["XGBoost"]["p1"]] + others
        hp = holm(ordered, 9)
        for j, name in enumerate(bases):
            mine[name]["p_holm"] = hp[j]
            ar = r[(r["h"] == 1) & (r["base"].str.startswith(name))].iloc[0]
            m = mine[name]
            rows.append({"окно": win, "база": name, "T автор": int(ar["T"]), "T мой": m["T"], "lag автор": int(ar["lag"]), "lag мой": m["L"],
                         "М17 гибрид авт": ar["m17_hybrid"], "мой": m["m17a"], "М17 база авт": ar["m17_base"], "моя": m["m17b"],
                         "Δ% авт": ar["hybrid_better_pct"], "Δ% мой": m["delta"], "DM* авт": ar["dm_hln"], "DM* мой": m["dm_hln"],
                         "p1 авт": ar["p1"], "p1 мой": m["p1"], "p_holm авт": ar["p_holm"], "p_holm мой": m["p_holm"],
                         "p_boot авт": ar["p_boot"], "p_boot мой": m["p_boot"], "ΣD−ΔM17": m["sumD_check"], "строк": m["rows"], "статус авт": ar["status"]})
    out = pd.DataFrame(rows)
    out.to_csv(vr5.OUT + "v5_result.csv", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print(out.T.to_string())


if __name__ == "__main__":
    main()
