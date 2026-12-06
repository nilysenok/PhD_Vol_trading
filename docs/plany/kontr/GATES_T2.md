# GATES T2 — тест хэшей K21 и карточки круга 8 (06.12.2026)

G1 причина подтверждена
CHECK: python3 -m pytest tests/test_kontr_pr_k21_hesh.py -q (до правки) + чтение `variant._bez_novyh_umolchanij`, `varianty/H07.json`
EXPECT: падение только на H-карточке с новым полем не по умолчанию; хэш карточек A–G не менялся
EVIDENCE: до правки `1 failed, 2 passed` на H07 (`"gruppy": "otrasli"` — поле K21 не по умолчанию, `hesh_do_k21` его отбрасывает, `variant.hesh` — нет, это закономерно). Тест перебирал `*.json` без `KARTOCHKA_*`, т.е. и H01–H28. Дефект области теста, не кода: после правки хэш всех 168 разных карточек кругов 1–7 равен правилу до K21.

G2 тест зелёный; инвариант для карточек 1–7 сохранён; проверка для H добавлена
CHECK: python3 -m pytest tests/test_kontr_pr_k21_hesh.py -q
EXPECT: 4 passed
EVIDENCE: `4 passed in 0.59s`. Список — объединение `KARTOCHKA_1..7.json`: 172 записи, 168 разных (A–G; 4 повтора между карточками), assert на 168 и буквы A–G. Новый тест `test_kartochki_kruga_8_novye_polya_vhodyat_v_hesh`: H с новым полем не по умолчанию (beta_okno≠250 / gruppy / cena_z) — хэш ≠ хэшу без новых полей (не менее 14: H07–H16, H17–H20); H только с умолчаниями (H01–H06, H18 с baza) — хэш равен. Без skip/xfail.

G3 два мутанта пойманы (копия кода в scratchpad/t2/kopiya, скрипт mutanty.py; рабочее дерево не тронуто)
CHECK: python3 scratchpad/t2/mutanty.py
EXPECT: без мутанта 0; M1, M2 — падение
EVIDENCE: без мутанта `rc = 0 | 4 passed`; M1 (beta_okno не входит в хэш — `pop` вместо условного удаления) `rc = 1 | 1 failed, 2 passed`; M2 (умолчание gruppy входит в хэш прежней карточки) `rc = 1 | 1 failed`.

G4 полный прогон
CHECK: python3 -m pytest tests/test_kontr_pr_*.py -q
EXPECT: все passed
EVIDENCE: `838 passed in 66.35s`

Закрыто 4 из 4.
