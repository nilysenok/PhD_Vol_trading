"""VERIFY_S7B: независимая реализация HAR-J h5 (E2, P6/P3, Z.E2P6, G94/G80, контроль HAR-RV) и h1 (основа Z.K1E1 и кандидаты).
Модули gl3v не импортируются. Основа — библиотека `vlib.py` (копия проверяющего VERIFY_J10: чтение features_all, окна RV, МНК, КЛ, правило (24), бутстрап (42)).
Источник: moex_volatility/data/features/features_all.parquet, чтение с фильтром date <= 2026-02-27."""
import numpy as np
import pandas as pd

from vlib import *  # noqa: F401,F403

NAMES = sorted(T17)


def ewma_rv(df, lam, subst=True):
    """EWMA RV бумаги от начала ряда (adjust=True), RV <= 0 заменён последним положительным (Д4); только дни <= t."""
    s = rv_pos(df, subst)
    return s.groupby(df["ticker"], sort=False).transform(lambda x: x.ewm(alpha=1.0 - lam, adjust=True).mean()).to_numpy()


def design_of(F, df, name):
    """Регрессоры и признак «есть скачок». name: E1 (d, w+m, lnJ), E1nj (HAR-RV), E2 (d+w+m, lnJ), G94, G80."""
    xd, xw, xm, lj = F["x_d"].to_numpy(), F["x_w"].to_numpy(), F["x_m"].to_numpy(), F["l_jump"].to_numpy()
    if name == "E1":
        return np.column_stack([xd, xw + xm, lj])
    if name == "E1nj":
        return np.column_stack([xd, xw + xm])
    if name == "E2":
        return np.column_stack([xd + xw + xm, lj])
    if name in ("G94", "G80"):
        lam = {"G94": 0.94, "G80": 0.80}[name]
        return np.column_stack([lg(ewma_rv(df, lam)), lj])
    raise ValueError(name)


def groups_of(tk_tr, yl_tr, ng):
    """{бумага: индекс группы}: по возрастанию среднего ln y, при равенстве — по имени; array_split на ng групп подряд."""
    t = np.array(sorted(set(tk_tr)))
    mean = np.array([yl_tr[tk_tr == x].mean() for x in t])
    order = np.lexsort((t, mean))
    out = {}
    for gi, part in enumerate(np.array_split(order, min(ng, len(t)))):
        for i in part:
            out[str(t[i])] = gi
    return out


def forecast2(df, F, X, h, scope, het="fe", ng=0, sig=False, k=1, group_mode="train", train_hook=None):
    """Прогнозы ln F шагов Y; якорь A = 2017 + ⌊(Y−2017)/k⌋·k; обучение — пары с годом даты t < A−1 и полными окнами.
    het: pool (общий свободный член) | fe (свой у бумаги) | grp (ng групп по обучающим парам якоря; group_mode='whole' — мутант: по всей выборке)."""
    y, tp = targets(df, h)
    yr = df["date"].dt.year.to_numpy()
    ok = F["ok"].to_numpy() & np.isfinite(y)
    tick = df["ticker"].to_numpy()
    cod_t = pd.Categorical(tick, categories=NAMES).codes.astype(int)
    cache, out, comp = {}, [], {}
    for Y in STEPS[scope]:
        A = 2017 + (Y - 2017) // k * k
        if A not in cache:
            tr = np.where(ok & (yr < A - 1))[0]
            if train_hook is not None:
                tr = train_hook(tr, A, yr, tp)
            yt = np.log(y[tr] + EPS)
            if het == "pool":
                code_all, kk = np.zeros(len(df), int), 1
            elif het == "fe":
                code_all, kk = cod_t, 17
            else:
                if group_mode == "train":
                    mp = groups_of(tick[tr], yt, ng)
                else:  # мутант: состав групп по всем строкам с известной целью (в т. ч. будущим)
                    al = np.where(ok)[0]
                    mp = groups_of(tick[al], np.log(y[al] + EPS), ng)
                assert set(NAMES) <= set(mp), "бумага вне состава групп"
                code_all, kk = np.array([mp[t] for t in tick]), ng
                comp[A] = {g: sorted(t for t in mp if mp[t] == g) for g in range(ng)}
            b, a = fe_lstsq(X[tr], yt, code_all[tr], kk)
            res = yt - (X[tr] @ b + a[code_all[tr]])
            npar = X.shape[1] + (1 if het == "pool" else len(np.unique(code_all[tr])))
            s2 = float((res ** 2).sum() / (len(tr) - npar))
            cache[A] = (b, a, s2, code_all, len(tr), pd.Timestamp(tp[tr].max()))
        b, a, s2, code_all, ntr, mxtp = cache[A]
        te = np.where(ok & (yr == Y))[0]
        lnf = X[te] @ b + a[code_all[te]] + (s2 / 2 if sig else 0.0)
        out.append(pd.DataFrame({"date": df["date"].to_numpy()[te], "ticker": tick[te], "rv": y[te], "tp": tp[te], "lnf": lnf, "s2": s2, "n_train": ntr, "step": Y, "anchor": A, "max_tp_train": mxtp}))
    d = pd.concat(out, ignore_index=True)
    d["f"] = np.clip(np.exp(d["lnf"].to_numpy()), EPS, None)
    d.attrs["groups"] = comp
    return d


def cmp_author(mine, auth, name, rows):
    """Сверка с рядом автора: ключи, max |Δ ln F|, max |Δ rv|."""
    m = mine.merge(auth.rename(columns={"f": "fa", "rv": "rva"})[["date", "ticker", "fa", "rva"]], on=["date", "ticker"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    dl = np.abs(np.log(both["f"]) - np.log(both["fa"]))
    r = {"name": name, "n_mine": len(mine), "n_auth": len(auth), "n_both": len(both), "only_mine": int((m["_merge"] == "left_only").sum()),
         "only_auth": int((m["_merge"] == "right_only").sum()), "max_dlnF": float(dl.max()), "max_drv": float(np.abs(both["rv"] - both["rva"]).max())}
    rows.append(r)
    print(f"  {name}: мои {r['n_mine']}, автор {r['n_auth']}, общих {r['n_both']}, только мои {r['only_mine']}, только автора {r['only_auth']}, max|dlnF| {r['max_dlnF']:.3e}, max|drv| {r['max_drv']:.1e}", flush=True)
    return r
