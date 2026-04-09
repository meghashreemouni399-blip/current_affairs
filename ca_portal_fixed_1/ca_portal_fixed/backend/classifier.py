"""
Classification Module
Uses MPNet (all-mpnet-base-v2) sentence embeddings + Logistic Regression.
Exactly as described in the project technical script section 2.2:
  - MPNet generates 768-dim embeddings
  - LogisticRegression (multinomial) trains on top of embeddings
  - Inference: embed → predict_proba → confidence threshold 0.80
"""

import os
import logging
import numpy as np
from typing import Tuple, List

logger = logging.getLogger(__name__)

MODEL_DIR       = os.path.join(os.path.dirname(__file__), '..', 'models')
CLASSIFIER_PATH = os.path.join(MODEL_DIR, 'ca_classifier_mpnet.pkl')

CATEGORIES = [
    'Economy & Banking', 'Polity & Governance', 'International Relations',
    'Science & Technology', 'Schemes & Appointments', 'Reports & Indices',
    'Sports', 'Awards & Honours', 'Important Days & Obituaries',
    'Summits & Conferences', 'National News', 'State News', 'NOT_RELEVANT'
]

# Used only as keyword fallback when model not loaded
CATEGORY_PATTERNS = {
    'Economy & Banking': [
        'rbi', 'reserve bank', 'repo rate', 'gdp', 'inflation', 'fiscal deficit',
        'sebi', 'sensex', 'nifty', 'gst', 'budget', 'fdi', 'forex', 'rupee',
        'monetary policy', 'interest rate', 'cpi', 'wpi', 'banking', 'nbfc',
    ],
    'Polity & Governance': [
        'parliament', 'lok sabha', 'rajya sabha', 'constitution', 'supreme court',
        'high court', 'election commission', 'cabinet', 'bill passed', 'amendment',
        'act passed', 'ordinance', 'governor', 'chief justice', 'niti aayog',
    ],
    'International Relations': [
        'bilateral', 'mou signed', 'diplomatic', 'foreign minister', 'ambassador',
        'united nations', 'g20', 'brics', 'saarc', 'asean', 'treaty',
        'summit between', 'state visit', 'trade agreement', 'quad', 'nato',
    ],
    'Science & Technology': [
        'isro', 'nasa', 'satellite launch', 'space mission', 'drdo', 'iit',
        'artificial intelligence', 'quantum', 'nuclear', 'vaccine', 'genome',
        'spacecraft', 'rocket launch', 'innovation', '5g', 'semiconductor',
    ],
    'Schemes & Appointments': [
        'yojana', 'scheme launched', 'programme launched', 'portal launched',
        'appointed as', 'takes charge', 'new director', 'new ceo', 'inaugurated',
        'foundation stone', 'welfare scheme', 'abhiyan', 'mission launched',
    ],
    'Reports & Indices': [
        'index released', 'report released', 'ranking', 'survey', 'report by',
        'world bank', 'imf report', 'undp', 'human development index',
        'ease of doing business', 'global hunger', 'happiness report',
    ],
    'Sports': [
        'cricket', 'ipl', 'world cup', 'olympics', 'commonwealth games',
        'asian games', 'gold medal', 'silver medal', 'bronze medal',
        'championship', 'fifa', 'tennis', 'badminton', 'hockey', 'kabaddi',
    ],
    'Awards & Honours': [
        'padma', 'bharat ratna', 'nobel prize', 'oscar award', 'booker prize',
        'gallantry award', 'bravery award', 'conferred', 'national award',
        'received award', 'grammy', 'pulitzer', 'magsaysay',
    ],
    'Important Days & Obituaries': [
        'world day', 'international day', 'national day', 'observed on',
        'birth anniversary', 'death anniversary', 'foundation day',
        'passes away', 'passed away', 'demise', 'veteran dies', 'commemorat',
    ],
    'Summits & Conferences': [
        'cop conference', 'g20 summit', 'saarc summit', 'brics summit',
        'ministerial meet', 'world economic forum', 'davos', 'annual session',
        'global forum', 'international conference', 'summit held', 'conclave',
    ],
}

NOT_RELEVANT_SIGNALS = [
    'bollywood', 'celebrity gossip', 'horoscope', 'dating tips',
    'fashion week', 'beauty tips', 'tv serial', 'reality show',
    'box office', 'web series', 'hair care', 'skin care',
    'weight loss tips', 'movie review', 'gossip',
]


# ─── Training ────────────────────────────────────────────────────────────────

def train_classifier(dataset_path: str = None):
    """
    Train MPNet + Logistic Regression classifier as per script section 2.2.
    Steps:
      1. Load labeled dataset (text, category columns)
      2. Generate 768-dim MPNet embeddings for all texts
      3. 80/20 train-test split
      4. Train multinomial LogisticRegression(max_iter=1000)
      5. Evaluate and save with joblib
    """
    import pandas as pd
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    import joblib

    if dataset_path is None:
        dataset_path = os.path.join(
            os.path.dirname(__file__), '..', 'data', 'cleaned_dataset.csv'
        )

    logger.info("Loading dataset...")
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=['text', 'category'])
    df = df[df['text'].astype(str).str.split().str.len() >= 8]

    texts  = df['text'].astype(str).tolist()
    labels = df['category'].tolist()

    # Step 2: MPNet embeddings (768-dim)
    logger.info("Loading all-mpnet-base-v2...")
    mpnet = SentenceTransformer('all-mpnet-base-v2')
    logger.info(f"Encoding {len(texts)} articles...")
    embeddings = mpnet.encode(texts, show_progress_bar=True, batch_size=32)

    # Step 3: 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Step 4: Multinomial Logistic Regression on embeddings
    logger.info("Training LogisticRegression on MPNet embeddings...")
    clf = LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42)
    clf.fit(X_train, y_train)

    # Step 5: Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Validation Accuracy: {acc:.4f}")
    logger.info("\n" + classification_report(y_test, y_pred))

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, CLASSIFIER_PATH)
    logger.info(f"Classifier saved → {CLASSIFIER_PATH}")
    return acc


# ─── Inference ───────────────────────────────────────────────────────────────

class ArticleClassifier:
    """
    Live inference using MPNet + Logistic Regression.
    MPNet is loaded once and the same model is reused for
    deduplication embeddings (section 2.2a) — no extra compute.
    """

    def __init__(self):
        self.mpnet_model = None
        self.clf         = None
        self.is_loaded   = False
        self._load_models()

    def _load_models(self):
        try:
            import joblib
            from sentence_transformers import SentenceTransformer

            logger.info("Loading MPNet (all-mpnet-base-v2)...")
            self.mpnet_model = SentenceTransformer('all-mpnet-base-v2')

            if os.path.exists(CLASSIFIER_PATH):
                self.clf = joblib.load(CLASSIFIER_PATH)
                self.is_loaded = True
                logger.info("MPNet + LogisticRegression loaded successfully.")
            else:
                logger.warning(
                    f"No trained classifier at {CLASSIFIER_PATH}. "
                    "Run:  python scripts/train_model.py\n"
                    "Using keyword fallback until model is trained."
                )
        except Exception as e:
            logger.error(f"Model load error: {e}")

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Return 768-dim MPNet embedding for a single text.
        Reused for deduplication cosine similarity (section 2.2a).
        """
        if self.mpnet_model is None:
            return np.zeros(768)
        return self.mpnet_model.encode([text])[0]

    def get_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """Batch encode. Returns shape (n, 768)."""
        if self.mpnet_model is None:
            return np.zeros((len(texts), 768))
        return self.mpnet_model.encode(texts, batch_size=32, show_progress_bar=False)

    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify one article.
        As per script:
          emb = mpnet_model.encode([clean_text])
          probs = classifier.predict_proba(emb)[0]
          confidence = max(probs)
          category = classifier.classes_[np.argmax(probs)]
        """
        if not self.is_loaded or self.clf is None:
            return self._keyword_fallback(text)
        try:
            emb   = self.mpnet_model.encode([text])       # shape (1, 768)
            probs = self.clf.predict_proba(emb)[0]
            idx   = int(np.argmax(probs))
            return self.clf.classes_[idx], round(float(probs[idx]), 4)
        except Exception as e:
            logger.error(f"classify error: {e}")
            return self._keyword_fallback(text)

    def classify_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Batch classify. Returns [(category, confidence), ...]."""
        if not self.is_loaded or self.clf is None:
            return [self._keyword_fallback(t) for t in texts]
        try:
            embs  = self.mpnet_model.encode(texts, batch_size=32)
            probs = self.clf.predict_proba(embs)
            return [
                (self.clf.classes_[int(np.argmax(p))], round(float(np.max(p)), 4))
                for p in probs
            ]
        except Exception as e:
            logger.error(f"batch classify error: {e}")
            return [self._keyword_fallback(t) for t in texts]

    def is_exam_relevant(
        self, text: str, threshold: float = 0.80
    ) -> Tuple[bool, str, float]:
        """
        Returns (is_relevant, category, confidence).
        As per script: relevant if confidence > 0.8 AND category != NOT_RELEVANT.
        """
        tl = text.lower()
        for sig in NOT_RELEVANT_SIGNALS:
            if sig in tl:
                return False, 'NOT_RELEVANT', 0.30
        cat, conf = self.classify(text)
        return (conf >= threshold and cat != 'NOT_RELEVANT'), cat, conf

    def _keyword_fallback(self, text: str) -> Tuple[str, float]:
        """Simple keyword fallback used when classifier pkl is missing."""
        tl = text.lower()
        for sig in NOT_RELEVANT_SIGNALS:
            if sig in tl:
                return 'NOT_RELEVANT', 0.75
        scores = {
            cat: sum(1 for kw in kws if kw in tl)
            for cat, kws in CATEGORY_PATTERNS.items()
        }
        scores = {k: v for k, v in scores.items() if v > 0}
        if not scores:
            return 'NOT_RELEVANT', 0.50
        best = max(scores, key=scores.get)
        return best, min(0.68 + scores[best] * 0.05, 0.93)


# ─── Singleton ───────────────────────────────────────────────────────────────

_instance: ArticleClassifier = None


def get_classifier() -> ArticleClassifier:
    global _instance
    if _instance is None:
        _instance = ArticleClassifier()
    return _instance


# ─── Quick test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    clf = get_classifier()
    tests = [
        "RBI keeps repo rate unchanged at 6.5% monetary policy",
        "India launches PSLV satellite from Sriharikota ISRO",
        "India and Japan sign semiconductor cooperation MoU bilateral",
        "PM Modi inaugurates PM Surya Ghar yojana scheme solar energy",
        "India wins gold medal Asian Games 2026 100m sprint",
        "Padma Vibhushan awarded to renowned classical dancer",
        "Bollywood actor celebrity gossip movie review",
    ]
    for t in tests:
        cat, conf = clf.classify(t)
        mark = '✅' if cat != 'NOT_RELEVANT' and conf >= 0.8 else '❌'
        print(f"  {mark} [{cat}] ({conf:.2f}) {t[:70]}")
