"""Р4-V п.3: запуск сверки решений (42). Печатает: мой М17 dev (простая/точная), потеря %, верхняя 90 %, при двух вариантах розыгрыша; рядом заявленные."""
import numpy as np, pandas as pd
import p3_simple as P

# заявленные: (метка, простая, точная, h, loss_заявл, upper_заявл)
KAL = P.kal
tests = []


def lg(prefix_pat, kind, h):
    return lambda: P.raw_us(prefix_pat, [42, 43, 44], h, kind)


def us_x1():
    tp = P.tp_panel(5)
    parts = []
    for s in (42, 43, 44):
        d = P.rd("U/Us.X1.h5.s%d.parquet" % s)
        d = d.rename(columns={"F": "f", "y": "rv"})
        d = d.merge(tp.rename("tp").reset_index(), on=["date", "ticker"], how="left")
        parts.append(P.calibrate(d.dropna(subset=["tp"]), "KL4"))
    return P.combine(parts)


def t1s(name):
    d = P.rd("T1/" + name)
    d = d[(d.tp <= P.DEVEND) & (d.rv > 0)]
    return d[["date", "ticker", "rv", "tp", "f"]]


def u5s():
    return P.raw_us("T3/T3c6.U5s.h5.s%d.parquet", "KL1", 5) if False else lg("T3/T3c6.U5s.h5.s%d.parquet", "KL1", 5)()


cases = [
    ("NI h1 HAR-J K6x0 vs FINAL", lambda: KAL("KAL/KAL.HARU.KL1.dev.h1.parquet"), lambda: KAL("KAL/KAL.HARJ.KL1.dev.h1.parquet"), 1, 0.0506, 0.1807),
    ("NI h5 HAR-J K6x0 vs FINAL", lambda: KAL("KAL/KAL.HARU5.KL1.dev.h5.parquet"), lambda: KAL("KAL/KAL.HARJ.KL1.dev.h5.parquet"), 5, 0.0421, 0.1869),
    ("NI h5 K6x0 vs HAR-C", lambda: KAL("KAL/KAL.HARU5.KL1.dev.h5.parquet"), lambda: KAL("KAL/KAL.HARC.KL1.dev.h5.parquet"), 5, 0.9177, 1.5642),
    ("NI h1 XGB T2H.Kv vs T2-FULL", lambda: KAL("KAL/KAL.XGBH.KL1.dev.h1.parquet"), lambda: KAL("KAL/KAL.XGB.KL2.dev.h1.parquet"), 1, 0.5413, 2.3633),
    ("NI h5 XGB T2U.Kv.r2 vs T2-FULL.r2", lambda: KAL("KAL/KAL.XGBU.KL1.dev.h5.parquet"), lambda: KAL("KAL/KAL.XGB.KL4.dev.h5.parquet"), 5, -7.7038, 0.5530),
    ("NI h5 LGB U5 vs T3-FULL", lambda: KAL("KAL/KAL.LGBU5.KL1.dev.h5.parquet"), lambda: KAL("KAL/KAL.LGB.KL4.dev.h5.parquet"), 5, -7.2003, -0.3560),
    ("T1S h1 S1 vs FINAL", lambda: t1s("../T1/T1s.S1.KL1.dev.h1.parquet"), lambda: KAL("KAL/KAL.HARJ.KL1.dev.h1.parquet"), 1, 0.27, 0.87),
    ("T1S h1 S3 vs FINAL", lambda: t1s("../T1/T1s.S3.KL1.dev.h1.parquet"), lambda: KAL("KAL/KAL.HARJ.KL1.dev.h1.parquet"), 1, 2.85, 3.79),
    ("T1S h5 S1 vs FINAL", lambda: t1s("../T1/T1s.S1.KL1.dev.h5.parquet"), lambda: KAL("KAL/KAL.HARJ.KL1.dev.h5.parquet"), 5, 1.46, 3.30),
    ("US XGB X1 vs T2U.Kv.r2", us_x1, lambda: KAL("KAL/KAL.XGBU.KL1.dev.h5.parquet"), 5, 0.099, 4.412),
    ("US LGB U5s vs U5", u5s, lambda: KAL("KAL/KAL.LGBU5.KL1.dev.h5.parquet"), 5, -0.224, -0.144),
    ("US LGB L2 vs U5s", lg("U/Us.L2.h5.s%d.parquet", "KL1", 5), u5s, 5, -0.198, -0.050),
    ("US LGB L3 vs L2", lg("U/Us.L3.h5.s%d.parquet", "KL1", 5), lg("U/Us.L2.h5.s%d.parquet", "KL1", 5), 5, -0.050, 0.255),
    ("US LGB L4 vs L3", lg("U/Us.L4.h5.s%d.parquet", "KL1", 5), lg("U/Us.L3.h5.s%d.parquet", "KL1", 5), 5, -0.172, 0.146),
    ("US LGB L5 vs L4", lg("U/Us.L5.h5.s%d.parquet", "KL1", 5), lg("U/Us.L4.h5.s%d.parquet", "KL1", 5), 5, 0.531, 1.598),
    ("US LGB L4 vs T3-FULL (справочно)", lg("U/Us.L4.h5.s%d.parquet", "KL1", 5), lambda: KAL("KAL/KAL.LGB.KL4.dev.h5.parquet"), 5, -7.80, -1.37),
]
import sys


def main():
    P.SEEDMODE = sys.argv[1] if len(sys.argv) > 1 else "geo"
    robust = len(sys.argv) > 2 and sys.argv[2] == "robust"
    print("SEEDMODE", P.SEEDMODE, "robust" if robust else "")
    if robust:  # 20 других seed при том же B: разброс верхней границы и доля seed, при которых (б) выполнено
        print(f"{'случай':38s} {'seed2811':>9s} {'мин':>7s} {'медиана':>8s} {'макс':>7s} {'доля (б)≤1,0 из 20':>20s}")
        for name, fa, fb, h, l0, u0 in cases:
            a, b = fa(), fb()
            ups = [P.compare(a, b, h, seed=s)[3] for s in range(1, 21)]
            base = P.compare(a, b, h)[3]
            print(f"{name:38s} {base:9.3f} {min(ups):7.3f} {float(np.median(ups)):8.3f} {max(ups):7.3f} {sum(u <= 1.0 for u in ups):>20d}", flush=True)
        return
    print(f"{'случай':38s} {'M17 пр':>8s} {'M17 тч':>8s} {'потеря':>8s} {'(заявл)':>8s} {'верх90':>8s} {'(заявл)':>8s} {'верх90 иной RNG':>16s} {'(а)':>4s} {'(б)':>4s} {'n':>6s}")
    for name, fa, fb, h, l0, u0 in cases:
        a, b = fa(), fb()
        Ma, Mb, loss, up, n = P.compare(a, b, h)
        up2 = P.compare(a, b, h, variant="alt")[3]
        print(f"{name:38s} {Ma:8.4f} {Mb:8.4f} {loss:8.4f} {l0:8.4f} {up:8.4f} {u0:8.4f} {up2:16.4f} {'да' if loss <= 0.5 else 'нет':>4s} {'да' if up <= 1.0 else 'нет':>4s} {n:6d}", flush=True)


if __name__ == "__main__":
    main()
