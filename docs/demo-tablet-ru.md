# Демо-сценарий: плата Jetson + планшет

Проверено 2026-12-15. Детали установки контейнеров: `RUNBOOK_JETSON.md`, раздел «Zugang per WLAN und LAN».

## Что где

| Что | Где |
|---|---|
| Плата (Jetson Orin, <board-hostname>) | LAN `<jetson-ip>` (по DHCP, может смениться), пользователь `<user>`, код в `~/FB` |
| Сервер приложения | контейнер `fb-fb-1` (`compose.jetson.yaml`), порт `8888` |
| Wi-Fi платы | контейнер `fb-ap`, сеть **FB-Jetson**, плата = `192.168.50.1` |
| USB-проброс на планшет | контейнер `fb-adb` (`adb reverse tcp:8888`) |
| Пароли | `~/FB/.env` на плате: `FB_PASSWORD` (вход в приложение, логин `fb`), `AP_PASSWORD` (Wi-Fi FB-Jetson) |
| Планшет | Samsung SM-T230NW (Android 6), Samsung Browser |
| Тестовые видео | планшет: Movies/FB; плата: `~/FB/data/cand/*.mp4` |

Все три контейнера с `restart: unless-stopped` — после включения платы поднимаются сами.

## Включение

1. Включить плату, подождать ~1–2 мин.
2. Проверить (с ПК в сети <jetson-subnet>):
   ```
   ssh <user>@<jetson-ip> 'docker ps --format "{{.Names}} {{.Status}}"'
   ```
   Нужны `fb-fb-1 (healthy)`, `fb-ap`, `fb-adb`. Если `fb-fb-1` нет:
   ```
   cd ~/FB && docker compose -f compose.jetson.yaml up -d
   ```
3. Плата не находится по IP: пинг-свип подсети + `ip neigh`, MAC платы `<board-mac>`.

## Подключение планшета

**Вариант A — Wi-Fi (основной, планшет можно унести в другую комнату):**
1. Планшет → Настройки → WLAN → **FB-Jetson**, пароль `AP_PASSWORD` (уже сохранён на планшете).
2. Samsung Browser → **http://192.168.50.1:8888**
3. Логин `fb`, пароль `FB_PASSWORD`.

Работает, пока до планшета добивает сигнал платы (2,4 ГГц).

**Вариант B — USB-кабель к плате:** браузер → **http://localhost:8888**.

**Не работает:** сеть `<lan-ssid>` — из неё плата (<jetson-subnet>) недоступна. `<alt-ssid>` не проверена.

## Демо

1. «Choose file» → Movies → FB → выбрать ролик.
2. Запустить анализ, показать статистику игроков (касания мяча, километры).
3. Без загрузки видео — кнопка «Демо» (готовый результат `FB_DEMO_JOB`).

## Подсказки

- Логин удобнее вводить в портретной ориентации: в альбомной клавиатура Samsung открывается на весь экран.
- Управление планшетом с платы: `docker exec fb-adb adb shell ...` (скриншот: `screencap -p /sdcard/s.png`).
- Загрузить новые видео на планшет:
  ```
  docker cp clip.mp4 fb-adb:/tmp/ && docker exec fb-adb adb push /tmp/clip.mp4 /sdcard/Movies/FB/
  ```

## Выключение

Сервер можно не трогать. Если нужно: `docker compose -f compose.jetson.yaml stop` и `docker stop fb-ap fb-adb`. После ручного `stop` контейнеры сами не поднимутся, запускать через `up -d` / `docker start`.
