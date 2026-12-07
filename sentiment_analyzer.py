"""
sentiment_analyzer.py – Transformer-based market sentiment analysis.

Fallback chain:
  1. cardiffnlp/twitter-roberta-base-sentiment-latest  (3-class: POS/NEU/NEG)
  2. distilbert-base-uncased-finetuned-sst-2-english   (2-class: POS/NEG)
  3. TextBlob                                          (rule-based, offline)
"""

import re
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from config import SENTIMENT_MODEL_PRIMARY, SENTIMENT_MODEL_FALLBACK
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Label normalisation map ─────────────────────────────────────────────────
_LABEL_MAP = {
    "positive": "POSITIVE", "pos": "POSITIVE", "label_2": "POSITIVE",
    "negative": "NEGATIVE", "neg": "NEGATIVE", "label_0": "NEGATIVE",
    "neutral":  "NEUTRAL",  "neu": "NEUTRAL",  "label_1": "NEUTRAL",
}

_POS_WORDS = {
    "great","excellent","amazing","love","good","best","outstanding",
    "fantastic","wonderful","superb","terrific","brilliant","awesome",
    "profit","growth","surge","rally","bullish","beat","upgrade",
}
_NEG_WORDS = {
    "terrible","awful","hate","worst","bad","horrible","disappointing",
    "poor","loss","decline","crash","bearish","downgrade","warning",
    "risk","lawsuit","debt","miss","shortfall",
}


class MarketSentimentAnalyzer:
    """
    Sentiment analysis with a robust three-level fallback chain.
    All public methods return standardised result dicts so callers
    don't need to know which backend is active.
    """

    def __init__(self):
        self._pipeline = None
        self._model_name: str = ""
        self._tokenizer = None
        self._load_model()

    # ── Initialisation ──────────────────────────────────────────────────────

    def _load_model(self):
        """Try primary → fallback → TextBlob."""
        for model_id in (SENTIMENT_MODEL_PRIMARY, SENTIMENT_MODEL_FALLBACK):
            try:
                from transformers import pipeline, AutoTokenizer

                logger.info(f"Loading sentiment model: {model_id}")
                self._pipeline = pipeline(
                    "sentiment-analysis",
                    model=model_id,
                    tokenizer=model_id,
                    return_all_scores=True,
                )
                self._tokenizer = AutoTokenizer.from_pretrained(model_id)
                self._model_name = model_id
                logger.info(f"Sentiment model ready: {model_id}")
                return
            except Exception as exc:
                logger.warning(f"Could not load {model_id}: {exc}")

        logger.warning("Falling back to TextBlob (no transformer model available).")
        self._model_name = "textblob"

    @property
    def model_name(self) -> str:
        return self._model_name

    # ── Public API ──────────────────────────────────────────────────────────

    def analyze_text(self, text: str) -> Dict:
        """Analyse a single text and return a standardised result dict."""
        t0 = time.time()
        cleaned = self._preprocess(text)

        try:
            if self._pipeline:
                result = self._transformer_predict(cleaned)
            else:
                result = self._textblob_predict(cleaned)
        except Exception as exc:
            logger.error(f"Sentiment analysis error: {exc}")
            result = {"sentiment": "NEUTRAL", "confidence": 0.5, "scores": {"NEUTRAL": 0.5}}

        return {
            "text":            text,
            "cleaned_text":    cleaned,
            "sentiment":       result["sentiment"],
            "confidence":      result["confidence"],
            "scores":          result["scores"],
            "processing_time": round(time.time() - t0, 4),
            "model_used":      self._model_name,
        }

    def analyze_batch(self, texts: List[str], batch_size: int = 16) -> List[Dict]:
        """Analyse a list of texts.  Returns results in the same order."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for text in batch:
                results.append(self.analyze_text(text))
        return results

    def analyze_market_sentiment(
        self, texts: List[str], market_context: Optional[str] = None
    ) -> Dict:
        """
        Aggregate sentiment across a collection of market-related texts.
        Returns overall label, per-class ratios, and actionable insights.
        """
        if not texts:
            return {
                "overall_sentiment": "MIXED",
                "sentiment_distribution": {"positive": 0.33, "negative": 0.33, "neutral": 0.34},
                "average_confidence": 0.5,
                "total_texts_analyzed": 0,
                "insights": ["⚠️ No texts provided for analysis."],
                "individual_results": [],
            }

        individual = self.analyze_batch(texts)
        labels      = [r["sentiment"] for r in individual]
        confidences = [r["confidence"] for r in individual]
        n           = len(labels)

        counts   = pd.Series(labels).value_counts()
        pos_r    = counts.get("POSITIVE", 0) / n
        neg_r    = counts.get("NEGATIVE", 0) / n
        neu_r    = counts.get("NEUTRAL",  0) / n
        avg_conf = float(np.mean(confidences))

        overall = "BULLISH" if pos_r > 0.5 else "BEARISH" if neg_r > 0.5 else "MIXED"

        return {
            "overall_sentiment":       overall,
            "sentiment_distribution":  {"positive": pos_r, "negative": neg_r, "neutral": neu_r},
            "average_confidence":      avg_conf,
            "total_texts_analyzed":    n,
            "insights":                self._generate_insights(counts, avg_conf, n, market_context),
            "individual_results":      individual,
        }

    def get_sentiment_trends(
        self, texts_with_dates: List[Tuple[str, str]]
    ) -> pd.DataFrame:
        """
        Analyse texts paired with date strings; aggregate to daily trend.

        Args:
            texts_with_dates: list of (date_str, text) tuples

        Returns:
            DataFrame with columns: date, sentiment, confidence, sentiment_score
        """
        if not texts_with_dates:
            return pd.DataFrame()

        dates = [item[0] for item in texts_with_dates]
        texts = [item[1] for item in texts_with_dates]

        results = self.analyze_batch(texts)
        mapping = {"POSITIVE": 1, "NEUTRAL": 0, "NEGATIVE": -1}

        df = pd.DataFrame(
            {
                "date":            pd.to_datetime(dates),
                "sentiment":       [r["sentiment"] for r in results],
                "confidence":      [r["confidence"] for r in results],
                "sentiment_score": [mapping.get(r["sentiment"], 0) for r in results],
            }
        )

        daily = (
            df.groupby("date")
            .agg(
                sentiment       = ("sentiment",       lambda x: x.mode().iloc[0] if not x.mode().empty else "NEUTRAL"),
                confidence      = ("confidence",      "mean"),
                sentiment_score = ("sentiment_score", "mean"),
            )
            .reset_index()
        )
        return daily

    def explain_sentiment(self, text: str, result: Dict) -> str:
        """Return a human-readable explanation of a single analysis result."""
        sentiment  = result.get("sentiment", "UNKNOWN")
        confidence = result.get("confidence", 0.0)

        level = (
            "very high" if confidence > 0.9 else
            "high"      if confidence > 0.7 else
            "moderate"  if confidence > 0.5 else "low"
        )
        explanation = (
            f"The model classified this as **{sentiment}** with "
            f"{confidence:.1%} confidence ({level} certainty). "
        )

        words = set(text.lower().split())
        found_pos = words & _POS_WORDS
        found_neg = words & _NEG_WORDS

        if found_pos and sentiment == "POSITIVE":
            explanation += f"Key positive signals: {', '.join(list(found_pos)[:4])}. "
        elif found_neg and sentiment == "NEGATIVE":
            explanation += f"Key negative signals: {', '.join(list(found_neg)[:4])}. "

        explanation += f"Backend model: `{self._model_name}`."
        return explanation

    def benchmark(
        self, labelled_examples: List[Tuple[str, str]]
    ) -> Dict:
        """
        Evaluate model accuracy against gold-labelled examples.

        Args:
            labelled_examples: list of (text, true_label) tuples

        Returns:
            dict with accuracy, per-class precision/recall/F1
        """
        texts  = [t for t, _ in labelled_examples]
        truths = [l for _, l in labelled_examples]
        preds  = [r["sentiment"] for r in self.analyze_batch(texts)]
        confs  = [r["confidence"] for r in self.analyze_batch(texts)]

        correct  = sum(p == t for p, t in zip(preds, truths))
        accuracy = correct / len(truths)

        class_metrics: Dict[str, Dict] = {}
        for label in set(truths):
            tp = sum(1 for t, p in zip(truths, preds) if t == label and p == label)
            fp = sum(1 for t, p in zip(truths, preds) if t != label and p == label)
            fn = sum(1 for t, p in zip(truths, preds) if t == label and p != label)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec  = tp / (tp + fn) if (tp + fn) else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            class_metrics[label] = {"precision": prec, "recall": rec, "f1_score": f1}

        return {
            "overall_accuracy":   accuracy,
            "average_confidence": float(np.mean(confs)),
            "class_metrics":      class_metrics,
            "total_samples":      len(labelled_examples),
            "model_name":         self._model_name,
        }

    # ── Internal Helpers ────────────────────────────────────────────────────

    def _preprocess(self, text: str) -> str:
        text = str(text)
        text = re.sub(r"http\S+|www\.\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#(\w+)", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()

        if self._tokenizer:
            max_len = min(self._tokenizer.model_max_length, 512)
            tokens  = self._tokenizer.tokenize(text)
            if len(tokens) > max_len - 2:
                tokens = tokens[: max_len - 2]
                text   = self._tokenizer.convert_tokens_to_string(tokens)
        else:
            text = text[:512]

        return text

    def _transformer_predict(self, text: str) -> Dict:
        raw = self._pipeline(text)
        scores_list = raw[0] if isinstance(raw[0], list) else raw

        scores = {
            _LABEL_MAP.get(item["label"].lower(), item["label"].upper()): item["score"]
            for item in scores_list
        }
        best = max(scores, key=lambda k: scores[k])
        return {"sentiment": best, "confidence": scores[best], "scores": scores}

    def _textblob_predict(self, text: str) -> Dict:
        try:
            from textblob import TextBlob
            polarity = TextBlob(text).sentiment.polarity
        except ImportError:
            polarity = 0.0

        if polarity > 0.1:
            label, conf = "POSITIVE", min((polarity + 1) / 2, 1.0)
        elif polarity < -0.1:
            label, conf = "NEGATIVE", min((1 - polarity) / 2, 1.0)
        else:
            label, conf = "NEUTRAL", 1 - abs(polarity)

        return {"sentiment": label, "confidence": conf, "scores": {label: conf}}

    def _generate_insights(
        self,
        counts: pd.Series,
        avg_conf: float,
        n: int,
        context: Optional[str],
    ) -> List[str]:
        insights: List[str] = []
        pos = counts.get("POSITIVE", 0)
        neg = counts.get("NEGATIVE", 0)

        if pos > neg * 2:
            insights.append("🚀 Strong positive sentiment – potential buying signal.")
        elif neg > pos * 2:
            insights.append("📉 Strong negative sentiment – exercise caution.")
        else:
            insights.append("⚖️ Mixed sentiment – wait for clearer signal.")

        if avg_conf > 0.8:
            insights.append(f"🎯 High model confidence ({avg_conf:.1%}) – reliable signal.")
        elif avg_conf < 0.6:
            insights.append(f"⚠️ Low model confidence ({avg_conf:.1%}) – cross-check with other sources.")

        if n >= 100:
            insights.append(f"📊 High data volume ({n} texts) – statistically significant.")
        elif n < 20:
            insights.append(f"📊 Low data volume ({n} texts) – treat with caution.")

        ctx_map = {
            "stock":  "📈 Correlate with price action and volume for confirmation.",
            "crypto": "₿ Crypto sentiment can precede price moves by 6–24 hours.",
            "retail": "🛒 Customer sentiment directly influences conversion rates.",
            "forex":  "💱 Macro news sentiment drives short-term FX moves.",
        }
        if context and context.lower() in ctx_map:
            insights.append(ctx_map[context.lower()])

        return insights
