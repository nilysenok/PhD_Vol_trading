"""T2-T: регистрация ДО расчёта (`Chain.produce`, М-18, № 24/72/164), CLI отказывает на неизвестном флаге, реальные ряды T2
(только чтение): нет данных ≥ 2022, ворота X0 = карточка 1.2, реестр: reg раньше ряда и результата, дублей пар нет."""
from __future__ import annotations

import csv
import sys
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import evalq, reestr
from tests.gl3v_t2_helpers import ROOT, caught, mutant, real

T2OUT = ROOT / "data/regen/gl3v/T2"
REAL_REG = ROOT / "docs/otchety/gl3v/REESTR.csv"
KEYS = pd.DataFrame({"date": pd.to_datetime([f"{y}-03-01" for y in range(2017, 2022)] * 2), "ticker": ["A"] * 5 + ["B"] * 5})


def _fr(seed: int) -> pd.DataFrame:
    return KEYS.assign(step=KEYS["date"].dt.year, y=1.0, F0=1.0, F=1.0, trees=5, seed=seed)


def check_order(Ch, mp, tmp) -> None:
    store, steps = real("store"), real("steps")
    reg = tmp / "REESTR.csv"
    mp.setattr(Ch, "reestr", types.SimpleNamespace(
        register=lambda *a, **k: reestr.register(*a, path=reg, **k), record=lambda *a, **k: reestr.record(*a, path=reg, **k),
        read=lambda: reestr.read(reg)))
    mp.setattr(store, "OUT", tmp)
    ch = Ch.Chain(5)
    ch.ctx, ch.keys, log = (lambda sp: None), KEYS, []
    sp = real("spec").Spec()

    def fn(s):
        log.append(any(r["kind"] == "reg" and r["id"] == "T2-Z" and r["h"] == "5" for r in reestr.read(reg)))
        return _fr(s)

    ch.produce("T2-Z", sp, fn)
    assert log == [True, True, True], "расчёт начат до регистрации пары (id, h) в реестре (М-18)"
    rows = reestr.read(reg)
    assert [r["kind"] for r in rows] == ["reg", "res"] and rows[0]["team"] == "T2" and rows[0]["h"] == "5"
    ch.produce("T2-Z", sp, fn)
    assert len(log) == 3 and len(reestr.read(reg)) == 2, "повтор при готовых рядах: ни расчёта, ни новых строк реестра"
    store.path("T2-Z", 5, 44).unlink()
    mp.setattr(steps, "code_sha", lambda: "изменённый код")
    try:
        ch.produce("T2-Z", sp, fn)
    except RuntimeError:
        return
    raise AssertionError("код изменён после регистрации, а расчёт продолжен под старой строкой реестра")


def test_order_honest(monkeypatch, tmp_path):
    check_order(real("chain"), monkeypatch, tmp_path)


_REG = ("        if not store.exists(id_, self.h, seeds):  # готовые ряды считаны под записанным в мете sha; без них — регистрация до расчёта\n"
        "            self.reg(id_, sp, note, **extra)\n")
_LOAD = "        ser = {s: store.load(id_, self.h, s, self.keys) for s in seeds}\n"
CH_MUT = [("register_after_calc", (_REG, ""), (_LOAD, "        self.reg(id_, sp, note, **extra)\n" + _LOAD)),
          ("code_change_ignored", ('if rows[0]["code_sha"] != steps.code_sha():', "if False:"))]


@pytest.mark.parametrize("m", CH_MUT, ids=[m[0] for m in CH_MUT])
def test_order_mutants_caught(m, monkeypatch, tmp_path):
    M = mutant("chain", *m[1:], tag="ch_" + m[0])
    assert caught(check_order, M, monkeypatch, tmp_path), f"мутант {m[0]} не пойман"


@pytest.mark.parametrize("mod", ["chain", "extras", "report", "run_x0", "timing"])
def test_cli_unknown_flag_refused(mod, monkeypatch):
    """№ 212 (в): неизвестный флаг — отказ argparse (код 2) до любых вычислений и записи; --help — код 0."""
    M = real(mod)
    for argv, code in ((["x", "--h", "5", "--bogus"], 2), (["x", "--help"], 0), (["x", "--bogus"], 2)):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as e:
            M.main()
        assert e.value.code == code, f"{mod} {argv[1:]}: код {e.value.code}"


def _t2_reg(path=REAL_REG):
    return [r for r in reestr.read(path) if r["team"] == "T2" and r["kind"] == "reg"]


def _files(out, reg, scope):
    """Ряды только тех пар (id, h), что зарегистрированы в реестре со scope; не по имени файла (№ 189/190/204 г)."""
    return sorted(p for r in reg if r["scope"] == scope for p in out.glob(f"{r['id']}_h{r['h']}_s*.parquet"))


def check_dev(files) -> None:
    for p in files:
        d = pd.read_parquet(p, columns=["date", "step"])
        assert pd.to_datetime(d["date"]).max() <= pd.Timestamp("2021-12-31"), f"{p.name}: даты ≥ 2022 в dev"
        assert set(d["step"]) <= set(range(2017, 2022)), f"{p.name}: шаг вне dev"


def test_real_series_no_2022_in_dev():
    ps = _files(T2OUT, _t2_reg(), "dev")
    assert len(ps) >= 30, "нет рядов T2 для проверки"
    check_dev(ps)


def test_dev_guard_ignores_full_files_and_mutant_is_caught(tmp_path):
    """Файл full с датами 2022+ не мешает dev-сторожу; мутант, читающий все `T2-*` по имени, падает."""
    pd.DataFrame({"date": pd.to_datetime(["2021-03-01"]), "step": [2021]}).to_parquet(tmp_path / "T2-A_h5_s42.parquet")
    pd.DataFrame({"date": pd.to_datetime(["2023-03-01"]), "step": [2023]}).to_parquet(tmp_path / "T2-FULL_h5_s42.parquet")
    reg = [{"id": "T2-A", "h": "5", "scope": "dev"}, {"id": "T2-FULL", "h": "5", "scope": "full"}]
    check_dev(_files(tmp_path, reg, "dev"))
    with pytest.raises(AssertionError):
        check_dev(sorted(tmp_path.glob("T2-*_h*_s*.parquet")))  # мутант: выбор по имени


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_x0_gate_equals_card_1_2(h):
    """Ворота X0 (D-2) пересчитаны из сохранённого ряда: 5 годовых QLIKE = карточка 1.2 до 5e-5; X0b (generic-путь) побитно = X0."""
    d = pd.read_parquet(T2OUT / f"T2-X0_h{h}_s42.parquet")
    got = [float(evalq.qlike(g["y"][g["y"] > 0], g["F"][g["y"] > 0]).mean()) for _, g in sorted(d.groupby("step"))]
    assert np.allclose(got, real("core").PUBLISHED[h], atol=5e-5, rtol=0), f"h={h}: {np.round(got, 4)}"
    b = pd.read_parquet(T2OUT / f"T2-X0b_h{h}_s42.parquet")
    m = d.merge(b, on=["date", "ticker"], suffixes=("_0", "_b"), validate="one_to_one")
    # ряд X0 хранит и последние h строк 2021 с целью из 2022 (ворота как оригинал; ряд X0b — только dev-ключи): сравнение по общим ключам
    assert len(m) == len(b) and 0 < len(d) - len(m) <= 17 * h, f"h={h}: набор ключей X0b не подмножество X0"
    assert np.array_equal(m["F_0"], m["F_b"]), f"h={h}: X0b s42 не побитно равен X0"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_seeds_share_keys_and_targets(h):
    a, b, c = (pd.read_parquet(T2OUT / f"T2-X1a_h{h}_s{s}.parquet").sort_values(["date", "ticker"]).reset_index(drop=True) for s in (42, 43, 44))
    for x in (b, c):
        assert len(x) == len(a) and (x["date"].values == a["date"].values).all() and np.array_equal(x["y"], a["y"])
    assert not np.array_equal(a["F"], b["F"]), "зёрна дают один и тот же ряд (seed не влияет)"


NARUSH = ROOT / "docs/otchety/gl3v/REESTR_NARUSHENIYA.csv"


KIND = "res раньше ряда"  # единственный вид нарушения, который ловит детектор `_res_before_series`


def _known_violations(path=NARUSH, kind=KIND) -> set:
    """Тройки (id, h, scope) перечня того вида, к которому применим детектор; строки других видов (класс № 226 (б)) пропускаются.
    kind=None — без фильтра (только для мутанта «фильтр снят»)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["id"], r["h"], r["scope"]) for r in csv.DictReader(f) if kind is None or r["narushenie"] == kind}


def _t2_rows():
    return [r for r in reestr.read(REAL_REG) if r["team"] == "T2"]


def _res_before_series(allrows, out=T2OUT) -> set:
    """Тройки (id, h, scope), у которых res записана раньше последнего ряда."""
    bad = set()
    for x in allrows:
        if x["kind"] != "res":
            continue
        fs = sorted(out.glob(f"{x['id']}_h{x['h']}_s*.parquet"))
        if fs and datetime.fromisoformat(x["time"]).timestamp() < max(p.stat().st_mtime for p in fs) - 1.0:
            bad.add((x["id"], x["h"], x["scope"]))
    return bad


def check_listed(allowed: set) -> None:
    """Перечень не индульгенция: каждая строка T2 в нём — настоящее нарушение; нарушение вне перечня — красное."""
    allrows = _t2_rows()
    t2_ids = {r["id"] for r in allrows}
    bad = _res_before_series(allrows)
    mine = {k for k in allowed if k[0] in t2_ids}
    assert mine <= bad, f"лишние строки перечня (нарушения нет): {sorted(mine - bad)}"
    assert bad <= allowed, f"нарушения вне перечня: {sorted(bad - allowed)}"


def test_known_violations_list_matches_real_violations():
    check_listed(_known_violations())


def test_known_violations_list_mutants_caught():
    known = _known_violations()
    t2_ids = {r["id"] for r in _t2_rows()}
    mine = {k for k in known if k[0] in t2_ids}  # мутанты применимы только к строкам T2 вида «res раньше ряда»
    assert mine, "в перечне нет строк T2 вида «res раньше ряда»"
    for k in mine:  # мутант 1: перечень пропускает id
        with pytest.raises(AssertionError):
            check_listed(known - {k})
    with pytest.raises(AssertionError):  # мутант 2: лишняя строка (ряды есть, нарушения нет)
        check_listed(known | {("T2-X0", "1", "dev")})


def test_known_violations_rows_of_other_kind_or_team_are_skipped(tmp_path):
    """Законные строки перечня другого вида (T1-S2, (90)) или другой команды детектор пропускает и не падает; мутант «фильтр снят» ловится."""
    head = "id,h,scope,narushenie,dokazatelstvo,list,tolkovanie\n"
    own = [r for r in csv.DictReader(open(NARUSH, encoding="utf-8", newline="")) if r["narushenie"] == KIND]
    foreign = [("T1-S2-P1.KL0", "5", "dev", "регистрация тестом в боевой реестр"),  # другая команда и другой вид
               ("T2-X0", "1", "dev", "регистрация тестом в боевой реестр"),  # команда T2, но другой вид: детектор его не ловит
               ("T1-S2-X", "5", "dev", KIND)]  # нужный вид, но не команда T2: отсекается по составу рядов T2
    p = tmp_path / "narush.csv"
    p.write_text(head + "".join(f'{r["id"]},{r["h"]},{r["scope"]},{r["narushenie"]},"x",x,x\n' for r in own)
                 + "".join(f'{i},{h},{s},{n},"x",x,x\n' for i, h, s, n in foreign), encoding="utf-8")
    assert _known_violations(p) == _known_violations() | {("T1-S2-X", "5", "dev")}
    check_listed(_known_violations(p))  # лишние строки другого вида и команды не роняют проверку
    with pytest.raises(AssertionError):  # мутант: фильтр по виду снят — строка T2 другого вида становится «лишней»
        check_listed(_known_violations(p, kind=None))


def _check_scope(scope: str) -> None:
    allrows = [r for r in reestr.read(REAL_REG) if r["team"] == "T2"]
    reg = [r for r in allrows if r["kind"] == "reg" and r["scope"] == scope]
    keys = [(r["id"], r["h"], r["scope"]) for r in reg]
    assert len(set(keys)) == len(keys), f"дубли (id, h, scope={scope}) в реестре T2"
    for r in reg:
        id_, h = r["id"], r["h"]
        fs = sorted(T2OUT.glob(f"{id_}_h{h}_s*.parquet"))
        t_reg = datetime.fromisoformat(r["time"]).timestamp()
        if fs:
            assert min(p.stat().st_mtime for p in fs) >= t_reg - 1.0, f"{id_} h={h}: ряд создан раньше регистрации в реестре"
        for x in allrows:  # res необязательна до `--finish`; если есть — после reg и после рядов
            if x["kind"] == "res" and (x["id"], x["h"], x["scope"]) == (id_, h, scope):
                t_res = datetime.fromisoformat(x["time"]).timestamp()
                assert t_res >= t_reg, f"{id_} h={h}: результат записан раньше регистрации"
                if (id_, h, scope) in _known_violations():  # проверяется отдельно: test_known_violations_*
                    continue
                assert not fs or t_res >= max(p.stat().st_mtime for p in fs) - 1.0, f"{id_} h={h}: res раньше рядов"
    # порядок строк файла: reg раньше своей res
    first = {}
    for i, ln in enumerate(csv.reader(REAL_REG.read_text(encoding="utf-8").splitlines())):
        if i and ln[2] == "T2" and ln[4] == scope:
            first.setdefault((ln[0], ln[1], ln[5]), i)
    for (_, id_, h) in [k for k in first if k[0] == "res"]:
        assert first[("reg", id_, h)] < first[("res", id_, h)], f"{id_} h={h}: res раньше reg в файле"


def test_real_registry_before_series_and_no_duplicates():
    """Dev-часть реестра; строки scope=full — отдельный тест."""
    assert any(r["scope"] == "dev" for r in _t2_reg()), "нет dev-регистраций T2"
    _check_scope("dev")


def test_real_full_registered_before_series_dates_from_2017():
    full = [r for r in _t2_reg() if r["scope"] == "full"]
    if not full:
        pytest.skip("full ещё не регистрировался")
    _check_scope("full")
    for p in _files(T2OUT, full, "full"):
        d = pd.read_parquet(p, columns=["date"])
        assert pd.to_datetime(d["date"]).min() >= pd.Timestamp("2017-01-01"), f"{p.name}: даты full раньше 2017"
