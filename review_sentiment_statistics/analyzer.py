from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
import re
from typing import Any, Dict, Iterable, List, Optional


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for x in items:
        x = (x or "").strip()
        if not x or x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _looks_like_noise_entity(s: str) -> bool:
    t = (s or "").strip()
    if not t:
        return True
    # filter one-letter artifacts like "Ш"
    if len(t) <= 1:
        return True
    # filter pure punctuation
    if all(ch in "-–—.,:;!?()[]{}\"'«»" for ch in t):
        return True
    return False


def _safe_join_texts(texts: List[str], sep: str = "\n\n") -> str:
    cleaned = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    return sep.join(cleaned)


def _fallback_summary(text: str, max_chars: int = 600) -> str:
    t = " ".join((text or "").split())
    if not t:
        return ""
    # naive sentence split
    parts: List[str] = []
    buf = ""
    for ch in t:
        buf += ch
        if ch in ".!?":
            parts.append(buf.strip())
            buf = ""
        if len(" ".join(parts)) >= max_chars:
            break
    if not parts:
        return t[:max_chars].rstrip()
    out = " ".join(parts[:3]).strip()
    return out[:max_chars].rstrip()


_TOPIC_RULES: List[tuple[str, List[str]]] = [
    ("Доставка/отгрузка", ["достав", "сдэк", "отгруз", "приехал", "в пути"]),
    ("Упаковка/состояние", ["упаков", "короб", "мята", "антистат", "пупыр", "деформ", "хрупк"]),
    ("Качество/оригинальность", ["оригинал", "перемаркиров", "качество", "прошива", "id совпад"]),
    ("Ассортимент/наличие", ["ассортимент", "налич", "редк", "нашел", "в наличии"]),
    ("Цена", ["цена", "ценник", "дорог", "куса", "лучшие цены", "адекватн"]),
    ("Поддержка/сервис", ["поддерж", "техподдерж", "сервис", "менеджер", "перезвонил", "молчит"]),
    ("Возврат/гарантия", ["возврат", "экспертиз", "требуют", "квест", "битым пиксел", "разочар"]),
    ("Сайт/поиск", ["сайт", "поиск", "криво", "параметр", "выдает"]),
    ("Юрлицо/документы", ["юрлиц", "счет", "документ", "закрывающ", "партнер"]),
]


def _bullet_summary(texts: List[str], max_bullets: int = 7) -> List[str]:
    cleaned = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    if not cleaned:
        return []

    topic_counts: Dict[str, int] = {name: 0 for name, _ in _TOPIC_RULES}
    negish = 0
    posish = 0

    for t in cleaned:
        low = t.lower()
        emo = _heuristic_emotion_label(t)
        if emo in {"anger", "disgust"}:
            negish += 1
        elif emo == "joy":
            posish += 1

        for name, kws in _TOPIC_RULES:
            if any(kw in low for kw in kws):
                topic_counts[name] += 1

    ranked = sorted(topic_counts.items(), key=lambda kv: kv[1], reverse=True)
    bullets: List[str] = []

    total = len(cleaned)
    bullets.append(
        f"Общий тон: позитивных ≈ {posish}/{total}, негативных ≈ {negish}/{total}, остальное нейтрально/смешанно."
    )

    for name, cnt in ranked:
        if cnt <= 0:
            continue
        bullets.append(f"{name}: упоминаний {cnt}/{total}.")
        if len(bullets) >= max_bullets:
            break

    return bullets

_EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

_RU_EMOTION_LEXICON: Dict[str, set[str]] = {
    "joy": {
        "отлично",
        "отличный",
        "хорошо",
        "хороший",
        "рекомендую",
        "понрав",
        "быстро",
        "надежн",
        "приятно",
        "шикарн",
        "лучшие",
        "лучший",
        "адекватн",
        "оригинал",
        "в порядке",
        "супер",
    },
    "anger": {"возмут", "бесит", "ужасно", "позор", "кошмар"},
    "sadness": {"разочар", "жалко", "печал", "обид", "сорван", "деньги на ветер"},
    "fear": {"страш", "опасн", "взрыва", "взорвал", "рисков"},
    "disgust": {"отврат", "мерз", "тошнит", "гряз", "перемаркиров"},
    "surprise": {"неожидан", "внезап", "удив"},
}


def _heuristic_emotion_label(text: str) -> str:
    t = " ".join((text or "").lower().split())
    if not t:
        return "neutral"
    scores: Dict[str, int] = {e: 0 for e in _EMOTIONS}
    for emo, kws in _RU_EMOTION_LEXICON.items():
        scores[emo] += sum(1 for kw in kws if kw in t)
    if "!" in t:
        scores["anger"] += 1
    best = max(_EMOTIONS, key=lambda e: scores.get(e, 0))
    return best if scores.get(best, 0) > 0 else "neutral"


_KNOWN_RU_CITIES = {
    "москва",
    "санкт-петербург",
    "петербург",
    "новосибирск",
    "казань",
    "зеленоград",
}


def _heuristic_entities(texts: List[str]) -> Dict[str, Any]:
    raw: List[Dict[str, Any]] = []
    brands: List[str] = []
    cities: List[str] = []

    # Brands: common pattern — latin words / CamelCase / ALLCAPS tokens
    brand_re = re.compile(r"\b[A-Za-z][A-Za-z0-9\-]{1,}\b")
    # Cities: "в <Word>" plus known city list
    in_city_re = re.compile(r"(?:\bв|\bво)\s+([А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?)")

    for t in texts:
        if not isinstance(t, str) or not t.strip():
            continue
        for b in brand_re.findall(t):
            brands.append(b)
            raw.append({"entity_group": "ORG", "text": b})
        for m in in_city_re.findall(t):
            cities.append(m)
            raw.append({"entity_group": "LOC", "text": m})
        # Also match known city mentions anywhere
        low = t.lower()
        for c in _KNOWN_RU_CITIES:
            if c in low:
                # keep original casing if possible
                cities.append(c.title() if "-" not in c else "-".join(p.title() for p in c.split("-")))
                raw.append({"entity_group": "LOC", "text": c})

    return {
        "brands": _dedupe_preserve_order(brands),
        "cities": _dedupe_preserve_order(cities),
        "raw": raw,
    }


@dataclass
class ModelConfig:
    # Default for HF Inference provider. (Some older RU summarizers are deprecated on hf-inference.)
    summarization_model: str = "facebook/bart-large-cnn"
    emotion_model: str = "cardiffnlp/twitter-xlm-roberta-base-emotion"
    ner_model: str = "Davlan/xlm-roberta-base-ner-hrl"


class ReviewAnalyzer:
    """
    Анализатор для списка текстов:
    - summary (summarization pipeline)
    - sentiment distribution (text-classification pipeline)
    - NER entities (token-classification pipeline)
    """

    def __init__(
        self,
        config: Optional[ModelConfig] = None,
        device: int = -1,
    ) -> None:
        self.config = config or ModelConfig()
        self.device = device

        # Prefer Hugging Face Inference API (no torch needed).
        # If user installed local deps, they can still use local pipelines.
        self._backend = "api"
        self._client = None
        self._sum = None
        self._emo = None
        self._ner = None

        try:
            from huggingface_hub import InferenceClient  # type: ignore

            token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            if token and token.strip():
                # Pin provider explicitly; leaving it None can break provider auto-selection (StopIteration).
                self._client = InferenceClient(provider="hf-inference", token=token.strip())
            else:
                self._client = InferenceClient(provider="hf-inference")
        except Exception:
            self._client = None

        if self._client is None:
            # Fallback to local transformers pipelines (requires torch/transformers installed).
            from transformers import pipeline  # type: ignore

            self._backend = "local"
            self._sum = pipeline(
                "summarization",
                model=self.config.summarization_model,
                device=self.device,
            )
            self._emo = pipeline(
                "text-classification",
                model=self.config.emotion_model,
                device=self.device,
                truncation=True,
            )
            self._ner = pipeline(
                "token-classification",
                model=self.config.ner_model,
                device=self.device,
                aggregation_strategy="simple",
            )
        elif self._backend == "api":
            token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            if not token or not token.strip():
                raise RuntimeError(
                    "HF token not found. Put HF_TOKEN=... into .env (or export it) to use Inference API."
                )

    def summarize(self, texts: List[str], max_length: int = 128, min_length: int = 30) -> str:
        joined = _safe_join_texts(texts)
        if not joined:
            return ""

        # Transformers summarizers often have their own max input length limits.
        # We chunk by characters as a pragmatic fallback (token-aware chunking would require tokenizer access).
        # Keep chunks fairly small to avoid provider-side tokenization edge cases.
        chunk_size = 1200
        chunks = [joined[i : i + chunk_size] for i in range(0, len(joined), chunk_size)]
        partial_summaries: List[str] = []
        for ch in chunks[:8]:
            if self._backend == "api":
                assert self._client is not None
                try:
                    # Some provider/model combos reject generation kwargs even for summarization.
                    # Try with kwargs first, then retry without them.
                    try:
                        out = self._client.summarization(
                            ch,
                            model=self.config.summarization_model,
                            generate_parameters={"max_length": max_length, "min_length": min_length},
                            truncation="longest_first",
                        )
                    except Exception as e2:
                        if "generate_parameters" in str(e2):
                            out = self._client.summarization(
                                ch,
                                model=self.config.summarization_model,
                                truncation="longest_first",
                            )
                        else:
                            raise
                except Exception as e:
                    msg = str(e)
                    if "410" in msg and "deprecated" in msg.lower():
                        return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                    if "index out of range" in msg.lower():
                        return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                    if "403" in msg or "forbidden" in msg.lower():
                        return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                    return "\n".join(f"- {b}" for b in _bullet_summary(texts))

                summary_text = getattr(out, "summary_text", None)
                if isinstance(summary_text, str) and summary_text.strip():
                    partial_summaries.append(summary_text.strip())
            else:
                assert self._sum is not None
                out = self._sum(ch, max_length=max_length, min_length=min_length)
                if out and isinstance(out, list) and out[0].get("summary_text"):
                    partial_summaries.append(out[0]["summary_text"].strip())

        if not partial_summaries:
            return ""
        if len(partial_summaries) == 1:
            return partial_summaries[0]

        # Second-pass summary over the partial summaries
        combined = "\n".join(partial_summaries)
        if self._backend == "api":
            assert self._client is not None
            try:
                try:
                    out2 = self._client.summarization(
                        combined,
                        model=self.config.summarization_model,
                        generate_parameters={"max_length": max_length, "min_length": min_length},
                        truncation="longest_first",
                    )
                except Exception as e2:
                    if "generate_parameters" in str(e2):
                        out2 = self._client.summarization(
                            combined,
                            model=self.config.summarization_model,
                            truncation="longest_first",
                        )
                    else:
                        raise
            except Exception as e:
                msg = str(e)
                if "410" in msg and "deprecated" in msg.lower():
                    return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                if "index out of range" in msg.lower():
                    return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                if "403" in msg or "forbidden" in msg.lower():
                    return "\n".join(f"- {b}" for b in _bullet_summary(texts))
                return "\n".join(f"- {b}" for b in _bullet_summary(texts))
            summary_text2 = getattr(out2, "summary_text", None)
            if isinstance(summary_text2, str) and summary_text2.strip():
                return summary_text2.strip()
        else:
            assert self._sum is not None
            out2 = self._sum(combined, max_length=max_length, min_length=min_length)
            if out2 and isinstance(out2, list) and out2[0].get("summary_text"):
                return out2[0]["summary_text"].strip()
        return combined.strip()

    def emotion_percentages(self, texts: List[str]) -> Dict[str, float]:
        cleaned = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
        if not cleaned:
            return {e: 0.0 for e in _EMOTIONS}

        labels: List[str] = []

        if self._backend == "api":
            assert self._client is not None
            for t in cleaned[:400]:
                try:
                    out = self._client.text_classification(t, model=self.config.emotion_model)
                    if not isinstance(out, list):
                        out = list(out)  # type: ignore[arg-type]
                    if out:
                        best = max(out, key=lambda x: float(getattr(x, "score", 0.0)))
                        labels.append(str(getattr(best, "label", "neutral")).lower())
                    else:
                        labels.append(_heuristic_emotion_label(t))
                except Exception:
                    labels.append(_heuristic_emotion_label(t))
        else:
            assert self._emo is not None
            out_local = self._emo(cleaned)
            for r in out_local:
                labels.append(str(r.get("label", "neutral")).lower())

        counts = Counter()
        for lab in labels:
            lab = (lab or "").strip().lower()
            if lab not in _EMOTIONS:
                lab = "neutral"
            counts[lab] += 1

        total = sum(counts.values()) or 1
        return {e: round(100.0 * counts.get(e, 0) / total, 2) for e in _EMOTIONS}

    def ner(self, texts: List[str]) -> Dict[str, Any]:
        cleaned = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
        if not cleaned:
            return {"brands": [], "cities": [], "raw": []}

        # If API isn't available/reliable, use heuristic NER.
        if self._backend != "api":
            return _heuristic_entities(cleaned)

        raw_entities: List[Dict[str, Any]] = []
        for t in cleaned[:200]:
            if self._backend == "api":
                assert self._client is not None
                try:
                    ents = self._client.token_classification(
                        t, model=self.config.ner_model, aggregation_strategy="simple"
                    )
                except Exception as e:
                    return _heuristic_entities(cleaned)
            else:
                assert self._ner is not None
                ents = self._ner(t)
            if not isinstance(ents, list):
                try:
                    ents = list(ents)  # type: ignore[arg-type]
                except Exception:
                    ents = []

            for e in ents:
                if isinstance(e, dict):
                    raw_entities.append(e)
                else:
                    raw_entities.append(
                        {
                            "entity_group": getattr(e, "entity_group", None),
                            "entity": getattr(e, "entity", None),
                            "word": getattr(e, "word", None),
                            "text": getattr(e, "text", None),
                            "score": getattr(e, "score", None),
                            "start": getattr(e, "start", None),
                            "end": getattr(e, "end", None),
                        }
                    )

        brands: List[str] = []
        cities: List[str] = []

        for e in raw_entities:
            label = (e.get("entity_group") or e.get("entity") or "").upper()
            text = (e.get("word") or e.get("text") or "").strip()
            if not text:
                continue
            if _looks_like_noise_entity(text):
                continue

            # Common NER tagsets:
            # - ORG for organizations/brands
            # - LOC or GPE for locations/cities/countries
            if "ORG" in label:
                brands.append(text)
            elif "LOC" in label or "GPE" in label:
                cities.append(text)

        return {
            "brands": _dedupe_preserve_order([b for b in brands if not _looks_like_noise_entity(b)]),
            "cities": _dedupe_preserve_order([c for c in cities if not _looks_like_noise_entity(c)]),
            "raw": raw_entities,
        }

    def analyze(self, texts: List[str]) -> Dict[str, Any]:
        return {
            "summary": self.summarize(texts),
            "summary_bullets": _bullet_summary(texts),
            "emotion_percentages": self.emotion_percentages(texts),
            "entities": self.ner(texts),
        }


def analyze_texts(
    texts: List[str],
    *,
    summarization_model: str = ModelConfig.summarization_model,
    emotion_model: str = ModelConfig.emotion_model,
    ner_model: str = ModelConfig.ner_model,
    device: int = -1,
) -> Dict[str, Any]:
    analyzer = ReviewAnalyzer(
        config=ModelConfig(
            summarization_model=summarization_model,
            emotion_model=emotion_model,
            ner_model=ner_model,
        ),
        device=device,
    )
    return analyzer.analyze(texts)

