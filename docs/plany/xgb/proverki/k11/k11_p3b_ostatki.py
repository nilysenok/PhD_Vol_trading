"""К11-П п. 3 (дополнение): остатки валидации формы T2v/T2a - файлы ostatki/<ступень>/ против своей модели настройки (обучение: цель раньше 01.01.(Y-1); валидация: дата в Y-1).
Берёт функции k11_p2_derevya (свои) для якорей 2019, 2022, 2025. Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p3b_ostatki.py"""
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_opora_svoya as S  # noqa: E402
import k11_p2_derevya as D  # noqa: E402

if __name__ == "__main__":
    full = pd.read_parquet(D.MATRIX)
    full = pd.concat([full, D.extras(full)], axis=1)
    panel = S.load_panel()
    for h in (1, 5, 22):
        op = S.opora_lxc62g(panel, h, years=range(2014, 2026))
        st = D.VERSION[h]
        for y in (2019, 2022, 2025):
            m0 = D.meta_of(st, "SBER", h, y)
            cols, params, n, w = m0["cols"], m0["params"], int(m0["n_estimators"]), m0["w"]
            p = {**D.FIXED, **params, "max_depth": int(params["max_depth"]), "base_score": 0.0, "nthread": 1}
            cs = {t: D.setup(full, op, t, h, y) for t in D.TICKERS}
            mv = xgb.train(p, D.pool(cs, "tr", cols), num_boost_round=n)
            dmax, nr = 0.0, 0
            for t, c in cs.items():
                yva = D.shrink(c["bm"][c["va"]], mv.predict(D.dm(c, c["va"], cols), output_margin=True), w, c["wk"][c["va"]])
                r = pd.read_parquet(f"data/regen/gl3v/XGBTIK/ostatki/{st}/{t}_h{h}_{y}.parquet")
                assert len(r) == len(yva) and (r["tdate"] < pd.Timestamp(y, 1, 1)).all()
                dmax = max(dmax, float(np.max(np.abs(r["yhat"].to_numpy() - yva))))
                nr += len(r)
            print(f"h{h} якорь {y} {st}: строк остатков {nr}, max |yhat_файл - yhat_свой| = {dmax:.2e}", flush=True)
