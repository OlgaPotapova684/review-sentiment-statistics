# Review sentiment statistics

Мини‑проект на базе Hugging Face (по умолчанию через Inference API):

- Саммари по списку текстов
- Процентное соотношение эмоций (anger / disgust / fear / joy / sadness / surprise / neutral)
- Named Entity Recognition (NER): бренды (ORG) и города/локации (LOC/GPE)

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Примечание: локальный запуск через `transformers/torch` может не ставиться на некоторые версии Python (например, 3.14).
В этом проекте по умолчанию используется **Hugging Face Inference API** (токен из `.env`).

## Быстрый запуск (CLI)

1) Скопируйте пример окружения и вставьте токен Hugging Face:

```bash
cp .env.example .env
```

Откройте `.env` и заполните `HF_TOKEN=...`.

Подайте список строк в JSON:

```bash
python3 -m review_sentiment_statistics.cli --input examples/texts.json
```

Если у вас корпоративный прокси и Hugging Face отвечает `403`, попробуйте:

```bash
python3 -m review_sentiment_statistics.cli --no-proxy --input examples/texts.json
```

Если вы запускаете команды **в терминале внутри Cursor**, он может автоматически выставлять локальные proxy‑переменные (`HTTP_PROXY=http://127.0.0.1:...`) и при этом прямой DNS без них может не работать. В таком случае:

- запускайте проект в обычном Terminal.app/iTerm, или
- используйте `--no-proxy` только если у вас есть прямой выход в интернет без прокси.

Или через stdin (JSON-массив строк):

```bash
cat examples/texts.json | python3 -m review_sentiment_statistics.cli
```

## Что возвращает

CLI печатает JSON со структурой:

- `summary`: строка саммари
- `emotion_percentages`: проценты по эмоциям
- `entities`:
  - `brands`: список упомянутых организаций/брендов
  - `cities`: список городов/локаций
  - `raw`: исходные сущности (если нужен дебаг)

## Модели по умолчанию

- **Summarization**: `facebook/bart-large-cnn` (поддерживается провайдером `hf-inference`)
- **Emotion**: `cardiffnlp/twitter-xlm-roberta-base-emotion`
- **NER**: `Davlan/xlm-roberta-base-ner-hrl`

Модели можно переопределить флагами CLI: `--sum-model`, `--emo-model`, `--ner-model`.

