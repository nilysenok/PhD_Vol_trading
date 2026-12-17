# Реальная public download form получена

Один GET https://alfred.stlouisfed.org/series/downloaddata?seid=VIXCLS:
HTTP200 HTML,347459bytes, SHA2563afa139ac1feb16d3886cf9adf67ae90885c7524c884d41e8e10959ac28ca75b.
Budget500KB/30s соблюдён. Без auth/UA override/JS/redirect/POST/export.
Body/полные headers только ignored local_raw; quotes не разбирались.

Основная download form: method=POST, action пустой (тот же document URL).
Отдельные search/newsletter формы не являются download workflow.
В основной форме получены именно эти имена:

- form[units]: среди режимов lin (Levels); преобразование не навязывается.
- form[obs_start_date], form[obs_end_date].
- form[selected_vintage_dates][]: multiple select;3995 date options,
  диапазон22.11.2010–15.12.2026. Это нынешняя metadata опций, не доказательство
  фактической поставки/допустимости каждого исторического snapshot.
- form[entered_vintage_dates]: текстовый ввод произвольных vintage dates;
  официальный Download Data Help определяет разделение пробелами.
- form[file_type]:2=полные snapshots по vintage;3=только new/revised;
  1=observations by real-time period;4=initial releases only.
- form[file_format]:xlsx=Excel,csv=Zipped CSV.
- form[download_data]: submit button.

Не путать пространства параметров: UI form[file_type] задаёт OUTPUT MODE,
а form[file_format] — файл. API file_type/output_type называются иначе.
Comma-list API и graph CSV сюда не переносились. API key/token field
в основной разобранной форме не найден; hidden values не публиковались.

Это подтверждает реальную публичную форму для нескольких vintages одного
series и компактного real-time режима, а не только предположение из API.
Успешность anonymous POST/ZIP download, limits и точная PIT parity пока
не проверены: форма НЕ отправлялась. Нужен отдельный bounded pilot/review/
rootgo. Никаких следующих запросов, data export или чтения observation
values в этом шаге не было; old404/recoveryV2/collector/839/840 неизменны.
