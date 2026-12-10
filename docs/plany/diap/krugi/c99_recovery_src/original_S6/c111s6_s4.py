"""s4: заглядывание. (1) Сдвиг выхода В: порча open/high/low/close × U(0,5; 1,5) и volume × 7 баров с момента T0 (13:00 трёх дней) —
позиции на барах < T0 не меняются; мутация (выход на баре с наибольшим открытием 10:10…13:10 дня выхода) — меняются.
(2) Своя: порча баров 17 с 01.01.T (T 2019, 2021) — Шарпы окна выбора [02.04.2015; T−1] всех 27 точек С + В не меняются (позиции — с
неиспорченного рынка, порча — в ценах дней и в спреде); мутация (окно выбора до 30.06.T) — меняются."""
import sys, time
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6")
from c111s6_lib import *  # noqa
from c111s6_met import shN, zapis  # noqa
from c111s6_s3 import SETKA  # noqa


def isportit(q, T0, seed):
    rng = np.random.default_rng(seed); out = dict(q); out["bary"] = {}
    for t in q["bumagi"]:
        b = q["bary"][t].copy(); m = (b["vremya"] >= T0).to_numpy(); k = int(m.sum())
        for c in ("open", "high", "low", "close"):
            v = b[c].to_numpy(float).copy(); v[m] *= rng.uniform(0.5, 1.5, k); b[c] = v
        v = b["volume"].to_numpy(float).copy(); v[m] *= 7.0; b["volume"] = v
        out["bary"][t] = b
    return out


t0 = time.time(); print("старт", pd.Timestamp.now().strftime("%H:%M:%S"), flush=True)
R = rynok47(); st = R["stavka"]; d60, r0 = den61(R)
q, p1, p2 = pravila(R, B17, 17)
for i, T0 in enumerate(("2016-04-21 13:00", "2018-04-11 13:00", "2021-01-12 13:00")):
    T0 = pd.Timestamp(T0); qi = isportit(q, T0, 20261209 + i)
    rez = []
    for mut in (False, True):
        a, b = sdvig(q, p1, X_B, mut), sdvig(qi, p1, X_B, mut)
        rez.append(sum(int((a[t][(q["bary"][t]["vremya"] < T0).to_numpy()] != b[t][(q["bary"][t]["vremya"] < T0).to_numpy()]).sum()) for t in B17))
    print("ЗАГЛ В T0 %s: баров < T0 с другой позицией — правило %d, мутация %d" % (T0, *rez), flush=True)
    zapis("процедура: заглядывание В, порча с %s — правило %d, мутация %d" % (T0, *rez), "процедура")
EST0 = spred(R, B17)
POZ = {}
for tc in SETKA:
    qq, a1, a2 = pravila(R, B17, 17, None, tc); POZ[tc] = {t: np.maximum(sdvig(qq, a1, X_B)[t], a2[t]) for t in B17}


def okno(qx, EST, konec):
    return {tc: shN(dni_iz(qx, POZ[tc], adj_spreda(qx, POZ[tc], EST, True)), st, r0, konec, B17, 17) for tc in SETKA}


for i, T in enumerate((2019, 2021)):
    qi = isportit(q, pd.Timestamp(T, 1, 1), 777 + i); ESTi = spred(qi, B17)
    a, b = okno(q, EST0, "%d-12-31" % (T - 1)), okno(qi, ESTi, "%d-12-31" % (T - 1))
    am, bm = okno(q, EST0, "%d-06-30" % T), okno(qi, ESTi, "%d-06-30" % T)
    dr = max(abs(a[k] - b[k]) for k in SETKA); dm = max(abs(am[k] - bm[k]) for k in SETKA)
    vy = (max(SETKA, key=a.get) == max(SETKA, key=b.get)); vm = (max(SETKA, key=am.get) == max(SETKA, key=bm.get))
    print("ЗАГЛ своя T %d: max|ΔШ окна| правило %.2e (выбор тот же: %s), мутация %.3f (выбор тот же: %s)" % (T, dr, vy, dm, vm), flush=True)
    zapis("процедура: заглядывание своей, порча с 01.01.%d — max|ΔШ окна| %.2e; мутация (окно до 30.06) %.3f" % (T, dr, dm), "процедура")
print("сек", round(time.time() - t0), "конец", pd.Timestamp.now().strftime("%H:%M:%S"))
