"""Р7-T9, дефект № 230 (в) (найден `VERIFY_C9`): вход P5½ в кадре h22 равен ряду F замороженной единицы C8 h5, соединённому по ключу (date, ticker) — строка ТОГО ЖЕ d.
Мутант «прогноз P5½ дня d + 1» (значение следующей строки той же бумаги) живёт в копии `kadr9.py` во временном каталоге; основное дерево, боевые каталоги и реестр не пишутся (файлы C8 — только чтение)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from models_v2.gl3v.t4c9 import kadr9 as K

ORIG = 'fr["p5"], ok = join_key(k, u5["key"], u5["series"]["F"], fr["b0"])'
MUT = ('_f5 = pd.Series(u5["series"]["F"]).groupby(u5["key"]["ticker"].to_numpy()).shift(-1).fillna(pd.Series(u5["series"]["F"])).to_numpy()\n'
       '        fr["p5"], ok = join_key(k, u5["key"], _f5, fr["b0"])')  # P5½ дня d + 1 той же бумаги (в единице C8 строки внутри бумаги идут по возрастанию d)


def reference_p5(fr: dict) -> np.ndarray:
    """Независимое соединение: ряд F единицы C8 h5 по словарю (date, ticker) -> значение; строка кадра h22 берёт значение ТОГО ЖЕ d."""
    u5 = K.unit(5)
    ref = dict(zip(zip(u5["key"]["date"], u5["key"]["ticker"]), u5["series"]["F"]))
    return np.array([ref[(a, b)] for a, b in zip(fr["key"]["date"], fr["key"]["ticker"])])


def same_as_key_join(fr: dict) -> bool:
    return bool(np.array_equal(fr["p5"], reference_p5(fr)))


def load_mutant(tmp_path: Path):
    src = Path(K.__file__).read_text(encoding="utf-8")
    assert src.count(ORIG) == 1, "строка соединения P5½ в kadr9.py изменилась — обновить мутант"
    f = tmp_path / "kadr9_mut.py"
    f.write_text(src.replace(ORIG, MUT), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kadr9_mut_t9", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_h22_p5_input_equals_c8_h5_series_joined_by_key():
    fr = K.frame_dev(22)
    assert fr["n_in"] == len(fr["key"]) == 21097
    assert same_as_key_join(fr)
    assert not np.array_equal(fr["p5"], fr["b0"])                           # вход не подменён базой h22 (fill)
    assert len(set(map(float, fr["p5"]))) > 1000                            # не константа


def test_real_h22_full_frame_p5_equals_c8_h5_full_series_joined_by_key():
    ff = K.frame_full(22)
    d5 = K.full_frame(5)
    ref = dict(zip(zip(d5["date"], d5["ticker"]), d5["lnf"]))
    has = np.array([(a, b) in ref for a, b in zip(ff["key"]["date"], ff["key"]["ticker"])])
    assert int(has.sum()) == ff["n_in"] > 39000
    exp = np.array([ref[(a, b)] if (a, b) in ref else x for a, b, x in zip(ff["key"]["date"], ff["key"]["ticker"], ff["b0"])])
    assert np.array_equal(ff["p5"], exp)                                    # на full: строка того же d, где входа нет — база


def test_mutant_p5_of_day_d_plus_1_in_dev_frame_h22_is_caught(tmp_path):
    mut = load_mutant(tmp_path)
    fr = mut.frame_dev(22)                                                  # собственные ворота кадра мутанта проходят (все строки со входом)
    assert fr["n_in"] == len(fr["key"])
    assert not same_as_key_join(fr)                                         # а сверка с соединением по ключу — нет
    assert float(np.mean(fr["p5"] != reference_p5(fr))) > 0.9               # сдвиг меняет почти все строки (последняя строка бумаги — исключение)


def test_mutant_copy_with_honest_join_is_not_flagged(tmp_path):
    """Контроль самого теста: копия без подмены (ORIG вместо MUT) проходит сверку — мутант ловится именно подменой, а не копированием."""
    src = Path(K.__file__).read_text(encoding="utf-8")
    f = tmp_path / "kadr9_copy.py"
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kadr9_copy_t9", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert same_as_key_join(mod.frame_dev(22))


def test_main_tree_not_touched_by_mutant(tmp_path):
    before = (Path(K.__file__)).read_bytes()
    load_mutant(tmp_path)
    assert Path(K.__file__).read_bytes() == before and (tmp_path / "kadr9_mut.py").exists()
