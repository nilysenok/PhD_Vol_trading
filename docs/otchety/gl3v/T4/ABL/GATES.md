# GATES Р8-ABL

G1 Карточка и регистрация до счёта
CHECK: python3 -W ignore -m models_v2.gl3v.t4abl.reg --write (выполнен до счёта 01.12 02:02); повтор после счёта: --dry-run
EXPECT: до счёта «пар: 42 … N (без BASE): 39»; после счёта отказ «регистрация после счёта не допускается»
EVIDENCE: регистрация dev 02:02:29, full 02:05:08 (записи T4ABLH1.BASE в реестре); «пар: 42 {1: 24, 5: 10, 22: 8} N (без BASE): 39 code_sha cfd31fb15196»; повтор --dry-run сейчас: Refusal «в реестре уже есть результаты T4ABL* окна dev» — закрыт

G2 Тесты t4abl с мутантами (№ 102, № 228, вложение)
CHECK: python3 -m pytest -q tests/test_gl3v_t4abl_*.py
EXPECT: все passed
EVIDENCE: 21 passed — закрыт

G3 Счёт dev, вложения BASE/T0/L0 побитно
CHECK: python3 -W ignore -m models_v2.gl3v.t4abl.run --check
EXPECT: check: ок
EVIDENCE: h1: ок, h5: ок, h22: ок, check: ок — закрыт

G4 Full и значимость, ворота (131)
CHECK: ls data/regen/gl3v/T4/T4ABLH*.sig_h*.json
EXPECT: три файла
EVIDENCE: T4ABLH1.sig_h1.json, T4ABLH22.sig_h22.json, T4ABLH5.sig_h5.json — закрыт

G5 Отчёт ABL.md против пересборки
CHECK: python3 -W ignore -m models_v2.gl3v.t4abl.rep --check
EXPECT: check: ок
EVIDENCE: check: ок — закрыт

Реестр: закрыто 5 из 5. Не выполнено вне гейтов: независимое воспроизведение (критерий 5), запись новых мутаций в mutations.md (вне владения листа).
