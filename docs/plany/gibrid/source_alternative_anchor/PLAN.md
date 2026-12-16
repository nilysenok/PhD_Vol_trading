# Ограниченный поиск альтернативной закрытой опоры

Проверить существующие LG/XGB OOF/validation/train-pred/calibration
артефакты и producer fit-cut/clock. HARJ дубликаты не исследуются.

1. Список путей и центральные ZIP-каталоги, без распаковки чисел.
2. Schema/footers; только затем date,ticker,part,seed,step metadata,
   с фильтром date<2019. Forecast/target values запрещены.
3. Первичный producer code: fit-cut, validation selection, refit,
   сериализация и clock. Код не исполняется и не импортируется.
4. SHA непрозрачных небольших архивов допустим для идентичности.
5. Конкретный artifact gate и ограничения, а не всеобщее отсутствие.

Никакого closed fit/replay. Нет model admission, full2019/OOS исходов.
