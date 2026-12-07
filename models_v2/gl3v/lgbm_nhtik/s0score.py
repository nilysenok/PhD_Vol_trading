"""Оценка рядов чистой S0 на dev: h22 — сырой М17 и под слоями версии (сама; членом ⅓ вместе с F3 и MON) к ENS.K; h1 — сырой М17 к `H1-5.OBA`. Знак: плюс — лучше. Файлов не пишет."""
from __future__ import annotations

from models_v2.gl3v.lgbm_nhtik import s0


def h22(root, series: dict) -> list:
    """series — {подпись: {зерно: кадр}}. Строки: подпись / сырой М17 / сама, % / членом, % / бумаг лучше (сама) / без 2020 (сама), %."""
    from models_v2.gl3v.lgbm_h22c import verd as W
    from models_v2.gl3v.lgbm_h22n import ens
    from models_v2.gl3v.lgbm_h22t import mir_t, ocenka_t as O22, reglam as rg
    e, _f, S = mir_t.build_env(root, [])
    D = e.D
    f3, mon = D["f3"].to_numpy(), D["mon"].to_numpy()
    f3s, mons = {x: D[f"n{x}"].to_numpy() for x in rg.SEEDS}, {x: D[f"m{x}"].to_numpy() for x in rg.SEEDS}
    out = [{"ряд": "ENS.K (действующая)", "сырой М17": ens.own_m17(D, ens.ens3(f3, mon, mon, 0.0)), "сама, %": 0.0, "членом, %": 0.0, "бумаг": 17, "без 2020, %": 0.0}]
    for lab, frames in series.items():
        xs, x = O22.geo_frames(D, frames)
        O22.add(e, S, f"S.{lab}.solo", x, xs)
        O22.add(e, S, f"S.{lab}.mem", ens.ens3(f3, mon, x, 1 / 3), {k: ens.ens3(f3s[k], mons[k], xs[k], 1 / 3) for k in rg.SEEDS})
        m, mm = W.met(D, S, "ENS.ALL", f"S.{lab}.solo.ALL"), W.met(D, S, "ENS.ALL", f"S.{lab}.mem.ALL")
        out.append({"ряд": lab, "сырой М17": ens.own_m17(D, x), "сама, %": m["gain_pct"], "членом, %": mm["gain_pct"], "бумаг": int(m["tickers_better"]),
                    "без 2020, %": e.sub_eff(S[f"S.{lab}.solo.ALL"], S["ENS.ALL"], ens.masks(D)["no2020"])})
    return out


def h1(root, frames: dict) -> dict:
    """Сырой М17 dev чистой S0 h1 (без слоёв, K1p не применялась) и М17 действующей H1-5.OBA (с TR, диапазоном и K1p)."""
    from models_v2.gl3v.lgbm_h1a import metrics
    from models_v2.gl3v.lgbm_h1f import devcmp, spec
    base = devcmp.saved_dev(spec.CANDS["H1-5.OBA"])["ens"]
    L = metrics.evalq.align({"b": metrics.geo(base), "c": metrics.geo(frames)})
    return {"М17 S0-1 h1 сырой": metrics.m17(L, "c"), "М17 H1-5.OBA": metrics.m17(L, "b"), "эффект, %": metrics.gain(L, "b", "c")}


def anchors(root, h: int, seeds=(42, 43, 44), out=s0.OUT) -> dict:
    """{зерно: кадр} h1 по якорным шагам 2017 / 2019 / 2021 (тест — Y и Y+1, без наложений, как у действующих h5, h1). Шаги 2018 и 2020 в оценку не входят (их тест перекрывает якорные)."""
    import pandas as pd
    from models_v2.gl3v.lgbm_s0 import fit as F
    names, dsha, res = F.columns(root, s0.VARIANT)[1], F.data_sha(root), {}
    for s in seeds:
        parts = [pd.read_parquet(s0.path_of(h, s, Y, s0.key_of(h, s, Y, False, names, dsha), "parquet", out)) for Y in F.ANCHORS]
        res[s] = pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
        if res[s].duplicated(["date", "ticker"]).any():
            raise SystemExit("отказ: якорные шаги дают дубли ключей")
    return res


def known(root) -> tuple:
    """Известный ответ: обёртка с исключением IRAO воспроизводит сохранённый ряд S0-1 h22 (seed 42, шаг 2017): (max |Δ ln F|, побитно)."""
    import numpy as np
    from models_v2.gl3v.lgbm_s0 import fit as F
    mat = F.build_matrix(root, s0.VARIANT, 22)
    mine = s0.step(mat, 22, 2017, 42, True, 1)["test"]
    saved = F.load(root, s0.VARIANT, 22, seeds=(42,), years=(2017,))[0][42]
    m = mine.merge(saved, on=["date", "ticker"], suffixes=("", "_s"), validate="one_to_one")
    d = float(np.abs(np.log(m["f"]) - np.log(m["f_s"])).max())
    return d, len(m) == len(saved) and d == 0.0
