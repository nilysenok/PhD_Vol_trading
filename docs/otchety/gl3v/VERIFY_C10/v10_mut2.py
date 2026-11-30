"""VERIFY_C10, G12 (дополнение): мутанты, которых не поймали тесты автора (W2, W3, W6, L1, S1) — неэквивалентны ли они на реальных данных dev h1 (моя реализация, мутации в моём коде).
Запуск: V10_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore v10_mut2.py -> stdout, mut2_log.txt"""
import numpy as np

import v10_core as C

fr = C.frame("dev")
key, b0, lk = fr["key"], fr["b0"], fr["lk"]
ser, _ = C.h1_series(fr, ["HG", "INT", "F1"])
out = []


def P(s):
    print(s, flush=True)
    out.append(s)


base = {n: ser[n] for n in ("HG", "INT", "F1")}
P(f"честные: М17 HG {C.m17_frame(key, base['HG']):.6f} INT {C.m17_frame(key, base['INT']):.6f} F1 {C.m17_frame(key, base['F1']):.6f}")

# W2: пул t+ < 8 января
o = C.closed
C.closed = lambda tp, D: np.flatnonzero(tp < D + np.timedelta64(7, "D"))
s, _ = C.h1_series(fr, ["HG"])
C.closed = o
P(f"W2 пул «закрыто + 7 дней»: HG меняется в {int((C.bits(s['HG']) != C.bits(base['HG'])).sum())} строках, М17 {C.m17_frame(key, s['HG']):.6f} (честный {C.m17_frame(key, base['HG']):.6f})")

# W3: правило «1 из 3» вместо «2 из 3»
od = C.decide_mean
C.decide_mean = lambda Gd, keys, min_w=2: od(Gd, keys, 1)
s, sn = C.h1_series(fr, ["HG", "INT"])
C.decide_mean = od
for n in ("HG", "INT"):
    P(f"W3 правило 1 из 3: {n} меняется в {int((C.bits(s[n]) != C.bits(base[n])).sum())} строках, М17 {C.m17_frame(key, s[n]):.6f} (честный {C.m17_frame(key, base[n]):.6f})")

# W6: итоговая модель года Y обучена на T последнего блока, а не на всём пуле
og = C.walk_g
src_blocks = C.blocks_of


def walk_w6(fr_, off, X, kind, **kw):
    cap = {}

    def blocks_cap(d, tp, P_, emb, *a, **k):
        r = src_blocks(d, tp, P_, emb, *a, **k)
        cap["T"] = r[-1][0]
        return r
    C.blocks_of = blocks_cap
    oc = C.closed
    try:
        # итоговый обучающий набор P заменяется на T последнего блока через подмену gbm_train/ weights не нужна: подменяем closed после выбора
        import types
        return og(fr_, off, X, kind, **kw)
    finally:
        C.blocks_of = src_blocks
        C.closed = oc


# честная реализация мутанта: свой цикл по годам
def hg_w6():
    d, tp, tk, y = fr["d"], fr["tp"], fr["tk"], fr["y"]
    ix = [fr["cols"].index(c) for c in C.HG_COLS]
    X = fr["X"][:, ix]
    eta = b0.copy()
    _, sn = C.walk_g(fr, b0, X, "gbm")
    for s_ in sn:
        Y = s_["year"]
        n = int(s_["point"])
        if not s_["active"] or n == 0:
            continue
        P_ = C.closed(tp, np.datetime64(f"{Y}-01-01"))
        T_ = C.blocks_of(d, tp, P_, 1)[-1][0]
        te = (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))
        bst = C.gbm_train(X[T_], y[T_], C.weights(tk[T_]), b0[T_], n)
        eta[te] = (b0 + C.gbm_g(bst, X, n))[te]
    return eta


s = hg_w6()
P(f"W6 итог на T последнего блока (без последних 84 t+ дат пула): HG меняется в {int((C.bits(s) != C.bits(base['HG'])).sum())} строках, М17 {C.m17_frame(key, s):.6f} (честный {C.m17_frame(key, base['HG']):.6f})")

# L1: HG на офсете K вместо B0
ix = [fr["cols"].index(c) for c in C.HG_COLS]
s, _ = C.walk_g(fr, lk, fr["X"][:, ix], "gbm")
P(f"L1 HG на ядре K вместо B0: М17 {C.m17_frame(key, s):.6f} (честный {C.m17_frame(key, base['HG']):.6f}); строк различается {int((C.bits(s) != C.bits(base['HG'])).sum())}")

# S1: F1 = 0,6 INT + 0,4 HG
f1 = 0.6 * base["INT"] + 0.4 * base["HG"]
P(f"S1 F1 с весами 0,6/0,4: М17 {C.m17_frame(key, f1):.6f} (честный {C.m17_frame(key, base['F1']):.6f}); строк различается {int((C.bits(f1) != C.bits(base['F1'])).sum())}")
with open(C.HERE / "mut2_log.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
