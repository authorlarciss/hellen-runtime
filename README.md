# hellen-runtime

Продуктовый sidecar Hellen: один локальный процесс, который поднимает
harness, archive и UI на loopback-портах и отдаёт shell-приложению один URL.

Это **не ядро** и не плагин. Ядро — `hellen-harness`, `hellen-agora`,
`hellen-ui` и их зависимости; runtime только собирает их.

## Dev

```bash
uv venv .venv
uv sync --extra dev
uv run python -m hellen_runtime
```

В stdout — одна JSON-строка:

```json
{"url": "http://127.0.0.1:...", "token": "..."}
```

Данные по умолчанию: `$XDG_DATA_HOME/hellen` или
`~/.local/share/hellen`. Для теста:

```bash
uv run python -m hellen_runtime --data-dir /tmp/hellen-dev
```

## Границы

- только loopback;
- токен генерируется на процесс и передаётся только UI-прокси;
- shell убивает процесс при выходе;
- порты выбирает ОС (`port=0`);
- данные пользователя не лежат в репозитории.
