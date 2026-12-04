"""Q1 (а): состав ансамбля — третий член из сохранённых dev-рядов LightGBM h22 под всеми слоями ENS.

Пул — все сохранённые dev-ряды LightGBM h22 первого набора (D8, без контроля к1 и без повторной регистрации MON = M22) и UPR10 (B, I117, L64, M2, T400, T600).
Ряд: s0 (среднее зёрен), если сохранён, иначе геом. среднее имеющихся зёрен 42–44; зёрна условия (д) — свои, где есть, иначе тот же ряд.
Третий член X: pre = (F3 · MON · X)^⅓, затем срез → пол → потолок → календарь (параметры PIT на самом ряде). Лучший X по всему dev — «оракул».
Контроль строки X — тот же X, циклически сдвинутый на 252 строки своей бумаги.
PIT-выбор: на дате d — ряд (ENS или ENS с одним из X) с минимальным средним QLIKE закрытых пар; это честная оценка выбора без знания будущего.
Добавлено после просмотра (помечено): контроль веса монотонной семьи F3^⅓ · MON^⅔ и третий член — среднее монотонной родни MON.
"""
from __future__ import annotations

import numpy as np

import r4_lib as R

T3 = "data/regen/gl3v/T3/"
UPR = "data/regen/gl3v/UPR10/UPR10.LG22.{}.dev.s{}.parquet"
T3_IDS = ("T3c2.F2", "T3.S0", "T3c2.Y1", "T3c4.NR2av", "T3c4.SHR", "T3c6.G22av", "T3c6.A22av", "T3c6.T22av", "T3c7.MONav", "T3c7.WDav", "T3c7.LVav", "T3c7.S10av",
          "T3c8.L1av", "T3c8.SMav", "T3c8.LMav", "T3c8.QOav", "T3c9.AGav", "T3c9.MKav", "T3c9.LVav", "T3c10H22.Y1", "T3c11.E22", "T3c11.Q22", "T3c11.ME22",
          "T3c11.MQ22", "T3c11.EQ22", "T3c11.MEQ22", "T3c12.F22", "T3c13.L1", "T3c13.L2")
UPR_IDS = ("B", "I117", "L64", "M2", "T400", "T600")
MONO = ("MON", "ME22", "MQ22", "MEQ22")  # ряды с монотонностью — родня MON


def _exists(rel: str) -> bool:
    return (R.EXT / rel).exists()


def gavg(vs: list) -> np.ndarray:
    return np.exp(np.mean([np.log(v) for v in vs], axis=0))


def load_pool(K) -> dict:
    """id → (ряд, {зерно: ряд})."""
    D, out = K.D, {}
    for i in T3_IDS:
        base = i[:-2] if i.endswith("av") else i
        own = {s: R.read_f(T3 + f"{base}.h22.s{s}.parquet", D) for s in R.SEEDS if _exists(T3 + f"{base}.h22.s{s}.parquet")}
        s0 = T3 + f"{i}.h22.s0.parquet"
        v = R.read_f(s0, D) if _exists(s0) else (gavg(list(own.values())) if own else None)
        if v is None:
            raise SystemExit(f"нет ряда {i}")
        out[i] = (v, {s: own.get(s, v) for s in R.SEEDS})
    for i in UPR_IDS:
        sv = {s: R.read_f(UPR.format(i, s), D) for s in R.SEEDS}
        out["UPR10." + i] = (gavg(list(sv.values())), sv)
    return out


def tri(K, x: np.ndarray, s: int | None = None) -> np.ndarray:
    """(F3 · MON · X)^⅓ на геом. среднем зёрен (s = None) или на зерне s."""
    D = K.D
    a, b = (D["f3"], D["mon"]) if s is None else (D[f"n{s}"], D[f"m{s}"])
    return np.exp((np.log(a.to_numpy()) + np.log(b.to_numpy()) + np.log(x)) / 3)


def build(K) -> tuple:
    pool = load_pool(K)
    rows, cand, cand_s = [], {}, {}
    for i, (v, sv) in pool.items():
        f = K.pipe(tri(K, v))
        fs = {s: K.pipe(tri(K, sv[s], s)) for s in R.SEEDS}
        cand[i], cand_s[i] = f, fs
        ce = float(np.corrcoef(np.log(K.rv / K.pre), np.log(K.rv / v))[0, 1])
        rows.append(K.row("Q1", f"(F3·MON·{i})^⅓ → все слои", f, "перебор сохранённых рядов", seeds=fs, ctrl=K.pipe(tri(K, K.roll_t(v))),
                          note=f"ряд один к ENS {K.eff(v):+.2f} %; corr ошибок ln с ENS-pre {ce:.3f}" + ("; родня MON (монотонность)" if any(m in i for m in MONO) else "")))
    names = list(cand)
    pk, ix = K.pit_pick([K.ens] + [cand[i] for i in names])
    pks = {s: K.pit_pick([K.ens_s[s]] + [cand_s[i][s] for i in names])[0] for s in R.SEEDS}
    ctrl = K.pit_pick([K.ens] + [K.pipe(tri(K, K.roll_t(pool[i][0]))) for i in names])[0]
    share = np.bincount(ix, minlength=len(names) + 1) / len(ix)
    top = ", ".join(f"{(['ENS'] + names)[j]} {share[j]:.2f}" for j in np.argsort(-share)[:4])
    rows.append(K.row("Q1", f"PIT-выбор третьего члена из {len(names)} рядов (или без него)", pk, "PIT", seeds=pks, ctrl=ctrl,
                      note=f"доля строк по выбору: {top}; контроль — тот же выбор, члены сдвинуты на 252 строки бумаги"))
    for nm, ids in ((f"среднее {len(names)} рядов", names), ("среднее рядов без монотонности", [i for i in names if not any(m in i for m in MONO)])):
        xb = gavg([pool[i][0] for i in ids])
        xbs = {s: gavg([pool[i][1][s] for i in ids]) for s in R.SEEDS}
        rows.append(K.row("Q1", f"(F3·MON·{nm} ({len(ids)}))^⅓ → все слои", K.pipe(tri(K, xb)), "без выбора", seeds={s: K.pipe(tri(K, xbs[s], s)) for s in R.SEEDS},
                          ctrl=K.pipe(tri(K, K.roll_t(xb)))))
    # после просмотра: вес монотонной семьи и среднее родни MON
    D = K.D
    w23 = lambda a, b: np.exp(np.log(a) / 3 + 2 * np.log(b) / 3)  # noqa: E731
    rows.append(K.row("Q1", "контроль веса: F3^⅓ · MON^⅔ → все слои (после просмотра)", K.pipe(w23(D["f3"].to_numpy(), D["mon"].to_numpy())), "после просмотра",
                      seeds={s: K.pipe(w23(D[f"n{s}"].to_numpy(), D[f"m{s}"].to_numpy())) for s in R.SEEDS},
                      note="вес MON по dev вырос монотонно до 1 (VERIFY_H22C, weight_scan_dev.csv): строка показывает, сколько даёт простой сдвиг веса"))
    mono = [i for i in names if any(m in i for m in MONO)]
    xm = gavg([pool[i][0] for i in mono])
    rows.append(K.row("Q1", f"(F3·MON·среднее родни MON: {', '.join(mono)})^⅓ → все слои (после просмотра)", K.pipe(tri(K, xm)), "после просмотра",
                      seeds={s: K.pipe(tri(K, gavg([pool[i][1][s] for i in mono]), s)) for s in R.SEEDS}, ctrl=K.pipe(tri(K, K.roll_t(xm)))))
    best = max(rows[:len(names)], key=lambda r: r["к_ENS_%"])
    rows.append(dict(best, ряд="оракул: лучший X по dev — " + best["ряд"], вид="оракул, не ожидание"))
    return rows, {f"Q1.{i}": (cand[i], cand_s[i]) for i in names}
