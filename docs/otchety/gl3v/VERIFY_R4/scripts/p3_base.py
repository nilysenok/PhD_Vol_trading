"""Р4-V п.3: чувствительность решения (42) к базе сравнения в U/S: последняя принятая (как в S_CARD) против точной и против стартовой рекомендованной."""
import numpy as np
import p3_simple as P
import p3_run as R
P.SEEDMODE = "lossavg"
exact_l = R.KAL("KAL/KAL.LGB.KL4.dev.h5.parquet")
start_l = R.KAL("KAL/KAL.LGBU5.KL1.dev.h5.parquet")
exact_x = R.KAL("KAL/KAL.XGB.KL4.dev.h5.parquet")
start_x = R.KAL("KAL/KAL.XGBU.KL1.dev.h5.parquet")
L4 = P.raw_us("U/Us.L4.h5.s%d.parquet", [42, 43, 44], 5, "KL1")
L5 = P.raw_us("U/Us.L5.h5.s%d.parquet", [42, 43, 44], 5, "KL1")
X1 = R.us_x1()
for name, a, b in [("L5 vs L4 (последняя принятая, как в S_CARD)", L5, L4), ("L5 vs T3c5.U5 (старт цепочки)", L5, start_l), ("L5 vs T3-FULL (точная)", L5, exact_l),
                   ("X1 vs T2U.Kv.r2 (последняя принятая)", X1, start_x), ("X1 vs T2-FULL.r2 (точная)", X1, exact_x)]:
    Ma, Mb, loss, up, n = P.compare(a, b, 5)
    print(f"{name:48s} M17 {Ma:.4f}/{Mb:.4f} потеря {loss:+.3f} % верх90 {up:+.3f} %  (а) {'да' if loss <= 0.5 else 'нет'} (б) {'да' if up <= 1 else 'нет'}")
