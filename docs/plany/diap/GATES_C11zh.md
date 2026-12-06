# GATES Ц11ж «Пересчёт-просмотр» (круг 10, волна 2) — 06.12.2026

Владение: `scripts/diap/luchshij_c_peresch.py` (нов.), `tests/diap/test_c_peresch.py` (нов.). Данные проверки не читаются; тесты — на подменах `test_c_progon`.

- G1: все Т проходят (без разрешения — отказ и загрузчик не вызван; замок до чтения и закоммичен до чтения; повтор — отказ; вариант не открыт — отказ; нет строки пары с текущим sha — отказ; строка `peresch.csv` и папка; сверка `zamki_peresch` чистая).
  CHECK: `python3 -m pytest tests/diap/test_c_peresch.py -q`
  EXPECT: 0 failed
  EVIDENCE: 19 passed in 0.98s
- G2: мутация «замок после чтения» поймана (и «разрешение не проверяется», «повтор разрешён»).
  CHECK: мутанты внутри `test_c_peresch.py` (monkeypatch)
  EXPECT: 0 failed
  EVIDENCE: входят в те же 19 passed: замок после чтения, разрешение не проверяется, разрешение не по sha — каждый мутант ловится
- G3: файл ≤ 500 строк, функция ≤ 60; `python3 -m py_compile`.
  CHECK: `wc -l scripts/diap/luchshij_c_peresch.py tests/diap/test_c_peresch.py && python3 -m py_compile scripts/diap/luchshij_c_peresch.py`
  EXPECT: строк < 500, код 0
  EVIDENCE: 143 и 233 строки; py_compile ok
