"""W8-U, проверки тестировщика: проверки `a_*(uw)` берут модуль `uw` (честный `wu_walk` или мутантная копия в tmp_path) и падают AssertionError.
Только синтетика: реальные календарь, F_A (W1-A1), S-RCK, состояние K; RV_syn = F_A·e^ε. Реальный ряд W8 — `test_s18_wu_real.py` (skipif: файла нет).
Seeds тестировщика (объявлены до запуска; ≥ 68100; 53000…56999 не используются; 68981 обойдён): 68101 нуль, 68102 квадратичный мир, 68103 PIT, 68110…68116 нуль и 68120…68121 квадратичный мир — малый прогон условий допуска (см. `test_s18_wu_chkver.py`).
Подмены — monkeypatch и копии исходников в tmp_path; дерево, ADMIT.*, CHECKPOINT, ALL_TRIALS не правятся; `--admit`/`--run` на боевых путях не вызываются."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wp_syn as S
from models_v2.s18 import wq_walk as Q
from models_v2.s18 import wu_walk as UW
import test_s18_wq_ver as WQ

SEED_NULL, SEED_QUAD, SEED_PIT, SEED_SYN_NULL, SEED_SYN_QUAD = 68101, 68102, 68103, 68110, 68111
CAUGHT = (AssertionError, SystemExit)
ROOT = WKD.ROOT
_C: dict = {}


def D() -> dict:
    if "D" not in _C:
        _C["D"] = UW.load()
    return _C["D"]


def rck_view(Ds: dict) -> dict:
    return dict(Ds, F0=Ds["FR"])


def world(kind: str, seed: int) -> dict:
    if (kind, seed) not in _C:
        d = D()
        Ds = dict(KS.with_rv(d, KS.null(d, seed) if kind == "null" else S.quadw(d, seed)))
        Ds["lnT"] = UW.trans_ln(rck_view(Ds))
        _C[(kind, seed)] = Ds
    return _C[(kind, seed)]


def mutant(tmp_path, mod: str, pairs, tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие old — ошибка теста (RuntimeError), не «поймано»."""
    src = (ROOT / "models_v2/s18" / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = tmp_path / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("mut_%s_%s_%d" % (mod, tag, len(_C)), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def run_df(uw, Ds, var, pool=None):
    return uw.assemble(Ds, var, uw.walk(Ds, var, pool))


def a_nest_wq(uw):
    """U1 = wq_walk.walk(F⁰ := F_A, "wq2") побитно; u1l = q2l, u1big = q2big."""
    n = len(D()["d"])
    for kind, seed in (("null", SEED_NULL), ("quad", SEED_QUAD)):
        Ds = world(kind, seed)
        for mine, qv in (("wu1", "wq2"), ("u1l", "q2l"), ("u1big", "q2big")):
            assert WQ.lnA_of(uw.walk(Ds, mine), n).tobytes() == WQ.lnA_of(Q.walk(Ds, qv), n).tobytes(), "[%s] %s ≠ wq_walk %s над F_A" % (kind, mine, qv)


def a_empty_pool(uw):
    """Пустой пул ⇒ F = F_A побитно у всех рядов и проверочных вариантов."""
    Ds = world("null", SEED_NULL)
    for v in list(uw.VARS) + list(uw.CHK):
        df = run_df(uw, Ds, v, pool=lambda a: np.array([], int))
        assert df["F"].to_numpy().tobytes() == Ds["F0"].tobytes(), "%s: пустой пул, F ≠ F_A" % v


def a_assemble(uw):
    """Активные строки вне маски: F = F_A·exp(lnA) (не S-RCK); остальные — F_A копией; колонка F_A — опора."""
    Ds = world("quad", SEED_QUAD)
    df = run_df(uw, Ds, "wu1")
    act = (df["active"] & ~df["masked"]).to_numpy()
    F, F0 = df["F"].to_numpy(), Ds["F0"]
    assert act.sum() > 1000 and np.allclose(F[act], F0[act] * np.exp(df["lnA"].to_numpy()[act]), rtol=1e-12, atol=0), "F ≠ F_A·exp(lnA)"
    assert F[~act].tobytes() == F0[~act].tobytes() and df["F_A"].to_numpy().tobytes() == F0.tobytes(), "вне активных строк F ≠ F_A или колонка F_A ≠ опоре"


def a_ridge(uw):
    """Независимый гребень МНК ln(RV/F_A), λ = (0,25; 0,5), свободный член без штрафа: параметры прохода = b(ε_A); тождество b(ε_A) = b(ε_R) − b(δ)."""
    Ds = world("quad", SEED_QUAD)
    L = np.r_[0.0, np.full(3, 0.25), np.full(3, 0.5)]
    mos = WQ.months(Ds)
    act = [r for _, _, r in uw.walk(Ds, "wu1") if r["active"]]
    assert len(mos) == len(act) == 75
    ident = 0.0
    for m, r in zip(mos, act):
        X, T = WQ.own_X(m, True)[0], m["T"]
        b = lambda e: np.linalg.solve(X.T @ X / len(X) + np.diag(2 * L), X.T @ e / len(X))  # noqa: E731
        bA, bR = (b(np.log(Ds["rv"][T] / f[T])) for f in (Ds["F0"], Ds["FR"]))
        bd = b(np.log(Ds["F0"][T] / Ds["FR"][T]))
        ident = max(ident, float(np.abs(bA - (bR - bd)).max()))
        assert np.abs(r["p"][:7] - bA).max() < 1e-9, "параметры формы ≠ независимому гребню по ε_A (опора, λ)"
    assert ident < 1e-10, "тождество гребня b(ε_A) = b(ε_R) − b(δ): %.2e" % ident


def a_u1c(uw):
    """U1c: ln A = ln mean_T(RV/F_A) побитно на активных строках, 0 в маске."""
    Ds = world("null", SEED_NULL)
    U = Ds["rv"] / Ds["F0"]
    n = 0
    for a, b, r in uw.walk(Ds, "wu1c"):
        if r["lnA"] is not None:
            T = RL.pool_of("CK", None, Ds["x"], a)
            T = T[~Ds["masks"]["main"][T]]
            okR = ~Ds["masks"]["main"][a:b]
            assert r["lnA"][okR].tobytes() == np.full(int(okR.sum()), np.log(np.mean(U[T]))).tobytes() and not r["lnA"][~okR].any(), "U1c ≠ ln mean_T U (месяц %d)" % a
            n += 1
    assert n == 75


def a_u1t(uw):
    """U1t = F_A·exp(ln A W6-Q2 этого мира) побитно — без подгонки и без калибровки."""
    Ds = world("quad", SEED_QUAD)
    assert run_df(uw, Ds, "wu1t")["F"].to_numpy().tobytes() == (Ds["F0"] * np.exp(Ds["lnT"])).tobytes(), "U1t ≠ F_A·exp(lnA_Q2)"


def a_load_base(uw):
    """F_A, ln A_Q2 = колонки сохранённых файлов побитно (не сдвинуты)."""
    FA, lnT = uw.load_base(rck_view(D()))
    assert FA.tobytes() == pd.read_parquet(uw.A_PATH, columns=["F"])["F"].to_numpy(float).tobytes(), "F_A ≠ колонке F W1-A1"
    assert lnT.tobytes() == pd.read_parquet(uw.Q2_PATH, columns=["lnA"])["lnA"].to_numpy(float).tobytes(), "ln A_Q2 ≠ колонке lnA W6-Q2"
    assert D()["F0"].tobytes() == FA.tobytes()


def _expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


def a_shift(uw, Dx=None):
    """W8-U1e: источник = позиция − 252 сессии без переноса (лаг 252 везде), вход Z["shift"], маска K1e (22 строки), подгонка = U1."""
    Dd = Dx or D()
    src, pos = np.asarray(Dd["src"]), np.asarray(Dd["pos"])
    lag = np.searchsorted(Dd["sdates"], Dd["d"]) - src
    assert (src == pos - 252).all() and (src >= 0).all() and (src < pos).all() and lag.min() == lag.max() == 252, "сдвиг ≠ ровно 252 сессии или с переносом"
    v, m = uw.spec("wu1e"), uw.spec("wu1")
    assert v["z"] == "shift" and all(v[k] == m[k] for k in ("fit", "quad", "lam")), "вход/подгонка U1e ≠ shift / U1"
    assert int(Dd["masks"]["shift"].sum()) == 22


def a_register(uw, mp, tmp_path):
    """Без регистрации счёт отказан до чтения данных (load не достигнут); выходной каталог подменён пустым — результат не зависит от того, есть ли уже боевые ряды."""
    mp.setattr(uw, "OUT", tmp_path)
    def boom(*a, **k):
        raise RuntimeError("достигнут load до отказа реестра")
    mp.setattr(uw, "load", boom)
    mp.setattr(uw.REG, "require", lambda *a, **k: (_ for _ in ()).throw(SystemExit("нет в реестре (подмена: состояние реестра не важно)")))
    _expect_refuse(lambda: uw.run("wu1"), "запуск без регистрации")


def a_repeat(uw, mp, tmp_path):
    """Повторная запись при существующем файле отказана до расчёта (реестр подменён пустышкой)."""
    (tmp_path / "W8-U1.parquet").write_bytes(b"x")
    mp.setattr(uw, "OUT", tmp_path)
    mp.setattr(uw.REG, "require", lambda *a, **k: None)
    mp.setattr(uw, "load", lambda: (_ for _ in ()).throw(RuntimeError("достигнут load при существующем файле")))
    _expect_refuse(lambda: uw.run("wu1"), "повторная запись")
    assert (tmp_path / "W8-U1.parquet").read_bytes() == b"x"


def a_run_chk(uw, mp):
    """Проверочные варианты (u1l, u1big) не записываются."""
    mp.setattr(uw.REG, "require", lambda *a, **k: None)
    mp.setattr(uw, "load", lambda: (_ for _ in ()).throw(RuntimeError("load")))
    _expect_refuse(lambda: uw.run("u1l"), "запись проверочного варианта")
