
# CapIntel AI (GPT-5 • Alpha Vantage V5)

Готово для **офлайна** и **онлайна**:
- Источники: **Local CSV → Alpha Vantage → Synthetic**.
- Вшит `ALPHAVANTAGE_API_KEY="demo"` (работает для `MSFT` и части FX). Для любых тикеров замени на свой ключ.
- В комплекте CSV: QQQ, AMD, AAPL, NVDA, SPY, SNOW (для мгновенного офлайн-теста).
- Поддержка загрузки своих CSV через интерфейс.
- GPT‑5 для текста, без раскрытия стратегии; авто-горизонт.

## Быстрый старт
1) `pip install -r requirements.txt`
2) (опционально) `.streamlit/secrets.toml`:
```
ALPHAVANTAGE_API_KEY="demo"   # замени на свой
OPENAI_API_KEY="sk-..."       # чтобы тексты писал GPT-5
```
3) `streamlit run app.py`
4) В интерфейсе смотри: «Источник данных: …». Для `MSFT` с demo ключом будет **AlphaVantage (demo)**; для QQQ/AMD и т.д. используй локальные CSV или свой ключ.

## Заметки
- Бесплатный ключ берётся тут: https://www.alphavantage.co/support/#api-key
- Лимиты бесплатного тарифа: ~5 запросов/мин.
