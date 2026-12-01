"""REB (№ 201): чувствительность пересборки к арифметике. Основная арифметика: float64, np.log, среднее pandas (попарное суммирование),
порядок строк как в файлах. Альтернативы: (1) math.fsum (точная сумма) в обратном порядке строк; (2) longdouble (80 бит) для потерь.
Печатается максимальная разность по 21 ячейке М17 общих ключей (модель × h)."""
import math

import numpy as np

import reb_ctx as X
import reb_lib as L


def m17_alt(lf, mode):
    vals = []
    for tk, g in lf.groupby("ticker"):
        if mode == "fsum":
            a = g["loss"].to_numpy()[::-1]
            vals.append(math.fsum(a) / len(a))
        else:
            a = g["loss"].to_numpy(dtype=np.longdouble)
            vals.append(float(np.sum(a, dtype=np.longdouble) / len(a)))
    return float(math.fsum(vals) / len(vals))


def main():
    x = X.compute()
    worst = {"fsum": 0.0, "longdouble": 0.0}
    for k, lf in x.cf.items():
        base = L.m17(lf)
        for mode in worst:
            worst[mode] = max(worst[mode], abs(m17_alt(lf, mode) - base))
    print("ячеек М17 %d; max |разность| fsum+обратный порядок %.3e; longdouble %.3e; допуск печати 0,5e-6 (6 знаков)"
          % (len(x.cf), worst["fsum"], worst["longdouble"]))
    ok = max(worst.values()) < 1e-10
    rng = np.random.default_rng(1)
    r = np.exp(rng.normal(0, 1, 1000000))
    f = np.exp(rng.normal(-5, 1, 1000000))
    y = r * f
    a = L.qlike_loss(y, f)
    b = np.array([yy / ff - math.log(yy / ff) - 1 for yy, ff in zip(y, f)])
    print("QLIKE: np.log против math.log на 1e6 парах, max |разность| %.3e" % float(np.max(np.abs(a - b))))
    print("арифметика не влияет на печатные значения" if ok else "ВНИМАНИЕ: арифметика влияет")
    # чувствительность бутстрапа DM: другой seed
    import reb_dm as D
    ps = []
    for (m, h), r in sorted(x.dm.items()):
        ps.append(abs(D.boot_p(r["D"], h, B=9999, seed=2812) - r["p_boot"]))
    print("p бутстрапа: max |p(seed 2812) − p(seed 2811)| = %.4f (случайная величина, B = 9999)" % max(ps))


if __name__ == "__main__":
    main()
