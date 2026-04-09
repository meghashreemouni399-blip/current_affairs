"""
Summarization Module
Uses BART-large-CNN (facebook/bart-large-cnn) for abstractive summarization.
For articles > 800 words (approx 1024 tokens), uses LexRank extractive
pre-summarization with MPNet sentence embeddings as fallback.

Exactly as described in project technical script sections 2.3 and 2.3a.
"""

import re
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── Lazy model cache ─────────────────────────────────────────────────────────
_bart_tokenizer = None
_bart_model     = None
_mpnet_model    = None  # reused from classifier if available


def _get_bart():
    """Load BART-large-CNN once and cache."""
    global _bart_tokenizer, _bart_model
    if _bart_tokenizer is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        logger.info("Loading facebook/bart-large-cnn...")
        _bart_tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-cnn')
        _bart_model     = AutoModelForSeq2SeqLM.from_pretrained('facebook/bart-large-cnn')
        logger.info("BART model loaded.")
    return _bart_tokenizer, _bart_model


def _get_mpnet():
    """Get MPNet model — reuse classifier instance if available, else load fresh."""
    global _mpnet_model
    if _mpnet_model is None:
        try:
            # Reuse already-loaded MPNet from classifier (no extra compute)
            from classifier import get_classifier
            clf = get_classifier()
            if clf.mpnet_model is not None:
                _mpnet_model = clf.mpnet_model
                return _mpnet_model
        except Exception:
            pass
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading MPNet for LexRank pre-summarization...")
            _mpnet_model = SentenceTransformer('all-mpnet-base-v2')
        except Exception as e:
            logger.error(f"MPNet load failed: {e}")
    return _mpnet_model


# ── LexRank extractive pre-summarizer (section 2.3a) ─────────────────────────

def _lexrank_extract(text: str, max_tokens: int = 950) -> str:
    """
    Extractive pre-summarization for long articles (>1024 tokens).
    Uses MPNet sentence embeddings + eigenvector centrality (LexRank).
    As per script section 2.3a:
      1. Split into sentences (nltk)
      2. Embed each sentence with MPNet
      3. Cosine similarity matrix (sklearn)
      4. Eigenvector centrality (networkx) to rank sentences
      5. Select top sentences until token budget reached
    """
    import nltk
    import numpy as np
    import networkx as nx
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)

    sentences = nltk.sent_tokenize(text)
    sentences = [s.strip() for s in sentences if len(s.split()) >= 5]
    if len(sentences) <= 3:
        return text

    mpnet = _get_mpnet()
    if mpnet is None:
        # Fallback: return first ~950 tokens worth of text
        words = text.split()
        return ' '.join(words[:800])

    # Step 2: MPNet sentence embeddings
    sent_embs = mpnet.encode(sentences, batch_size=32, show_progress_bar=False)

    # Step 3: Cosine similarity matrix
    sim_matrix = cosine_similarity(sent_embs)
    np.fill_diagonal(sim_matrix, 0)

    # Step 4: LexRank — eigenvector centrality
    graph  = nx.from_numpy_array(sim_matrix)
    try:
        scores = nx.eigenvector_centrality_numpy(graph)
    except Exception:
        scores = nx.pagerank(graph)

    # Step 5: Select top-ranked sentences until token budget
    ranked_indices = sorted(scores, key=scores.get, reverse=True)
    selected = []
    token_count = 0
    for idx in ranked_indices:
        sent = sentences[idx]
        toks = len(sent.split())
        if token_count + toks > max_tokens:
            break
        selected.append((idx, sent))
        token_count += toks

    # Restore original order
    selected.sort(key=lambda x: x[0])
    return ' '.join(s for _, s in selected)


# ── BART abstractive summarizer (section 2.3) ─────────────────────────────────

def _bart_summarize(input_text: str) -> Optional[str]:
    """
    Generate abstractive summary using BART-large-CNN.
    As per script:
      inputs = tokenizer(text, return_tensors='pt', max_length=1024, truncation=True)
      summary_ids = model.generate(max_length=150, min_length=50, num_beams=4,
                                   early_stopping=True, no_repeat_ngram_size=3)
      summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    """
    try:
        tokenizer, model = _get_bart()
        inputs = tokenizer(
            input_text,
            return_tensors='pt',
            max_length=1024,
            truncation=True
        )
        summary_ids = model.generate(
            inputs['input_ids'],
            max_length=150,
            min_length=50,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary.strip()
    except Exception as e:
        logger.error(f"BART summarization error: {e}")
        return None


def _format_bullets(summary: str, headline: str, num_bullets: int = 6) -> Optional[str]:
    """
    Convert BART output into bullet points.
    As per script: split sentences, prefix with '•', limit to 5-7 key points.
    Also removes any sentence that is just a rehash of the headline.
    """
    if not summary:
        return None

    # Split on sentence boundaries
    raw = re.split(r'(?<=[.!?])\s+', summary.strip())
    sentences = [s.strip().rstrip('.') for s in raw if len(s.split()) >= 5]

    if not sentences:
        return None

    # Remove headline-repeat bullets
    def _overlap(s1: str, s2: str) -> float:
        w1 = set(re.sub(r'[^a-z0-9\s]', ' ', s1.lower()).split()) - {
            'the', 'a', 'an', 'and', 'or', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'has', 'have'
        }
        w2 = set(re.sub(r'[^a-z0-9\s]', ' ', s2.lower()).split()) - {
            'the', 'a', 'an', 'and', 'or', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'has', 'have'
        }
        if not w1:
            return 0.0
        return len(w1 & w2) / len(w1)

    filtered = [s for s in sentences if _overlap(headline, s) < 0.55]
    if not filtered:
        filtered = sentences   # keep all if filtering removed everything

    # Limit to num_bullets (5-7 as per script)
    selected = filtered[:num_bullets]
    if not selected:
        return None

    bullets = []
    for sent in selected:
        if len(sent) > 220:
            sent = sent[:220].rsplit(' ', 1)[0] + '…'
        sent = sent[0].upper() + sent[1:]
        bullets.append(f'• {sent}.')

    return '\n'.join(bullets) if bullets else None


# ── Public API ────────────────────────────────────────────────────────────────

def generate_summary(
    headline: str,
    text: str,
    num_bullets: int = 6,
) -> Optional[str]:
    """
    Main summarization entry point.

    Pipeline (as per script section 2.3):
      1. If article > 800 words → LexRank extractive pre-summarization (section 2.3a)
         using MPNet sentence embeddings + networkx eigenvector centrality
      2. Feed resulting text to BART-large-CNN for abstractive summary
      3. Format output as 5-7 bullet points

    Returns:
        str  — bullet-point summary
        None — if content is too thin (article discarded)
    """
    body = (text or '').strip()
    if not body:
        body = headline

    word_count = len(body.split())

    # Step 1: Long article pre-processing (>800 words ≈ 1024 tokens)
    if word_count > 800:
        logger.debug(f"Article has {word_count} words — applying LexRank pre-summarization")
        input_text = _lexrank_extract(body, max_tokens=950)
    else:
        input_text = body

    # Step 2: BART abstractive summarization
    raw_summary = _bart_summarize(input_text)

    if not raw_summary:
        logger.warning("BART returned no summary — falling back to extractive")
        return _extractive_fallback(headline, body, num_bullets)

    # Step 3: Format as bullets (5-7 key points)
    bullets = _format_bullets(raw_summary, headline, num_bullets)

    if not bullets:
        return _extractive_fallback(headline, body, num_bullets)

    return bullets


def _extractive_fallback(headline: str, text: str, num_bullets: int = 6) -> Optional[str]:
    """
    Pure extractive fallback (no BART) used when BART is unavailable or fails.
    Scores sentences by TF-IDF-like word frequency + position + number density.
    Returns bullet points or None.
    """
    import math
    import re
    from collections import Counter

    STOPWORDS = {
        'the','a','an','and','or','but','in','on','at','to','for','of','with',
        'by','from','is','are','was','were','be','been','has','have','had',
        'this','that','these','those','it','its','as','also','which','who',
        'not','no','so','such','he','she','they','we','their','his','her',
        'said','says','told','according',
    }

    def _split(t):
        abbrevs = r'(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|approx|Rs|U\.S|U\.K)'
        p = re.sub(rf'\b({abbrevs})\.', r'\1<DOT>', t.strip())
        sents = re.split(r'(?<=[.!?])\s+', p)
        return [s.replace('<DOT>', '.').strip() for s in sents if len(s.split()) >= 6]

    sentences = _split(text)
    if not sentences:
        return None

    # Remove headline repeats
    def _hl_overlap(s):
        w1 = set(re.sub(r'[^a-z0-9\s]', ' ', headline.lower()).split()) - STOPWORDS
        w2 = set(re.sub(r'[^a-z0-9\s]', ' ', s.lower()).split()) - STOPWORDS
        if not w1: return 0.0
        return len(w1 & w2) / len(w1)

    body_sents = [s for s in sentences if _hl_overlap(s) < 0.55]
    if len(body_sents) < 2:
        body_sents = sentences

    # Word frequency scoring
    all_words = []
    for s in body_sents:
        all_words.extend(
            w.lower().strip('.,!?;:') for w in s.split()
            if w.lower().strip('.,!?;:') not in STOPWORDS and len(w) > 2
        )
    tf = Counter(all_words)
    total = max(sum(tf.values()), 1)
    doc_cnt = Counter()
    for s in body_sents:
        doc_cnt.update(set(w.lower().strip('.,!?;:') for w in s.split()))
    n = len(body_sents)

    NUM_PAT = re.compile(r'\b\d+(?:\.\d+)?(?:\s*%|\s*crore|\s*billion|\s*lakh)?\b')
    IMPORTANT = ['launched','inaugurated','signed','appointed','won','first','india',
                 'government','scheme','awarded','ranked','record','approved','passed']

    def score(sent, pos):
        words = sent.lower().split()
        if not words: return 0.0
        ws = sum(
            (tf.get(w.strip('.,!?;:'), 0)/total) *
            math.log((n+1)/(doc_cnt.get(w.strip('.,!?;:'), 0)+1))
            for w in words
        ) / len(words)
        ks = sum(1 for t in IMPORTANT if t in sent.lower()) * 0.15
        ns = min(len(NUM_PAT.findall(sent)) * 0.12, 0.35)
        ps = 0.25 if pos == 0 else (0.15 if pos <= n*0.2 else 0.0)
        lp = 1.0 if len(words) <= 35 else 0.75
        return (ws + ks + ns + ps) * lp

    scored = sorted(
        enumerate(body_sents),
        key=lambda x: score(x[1], x[0]),
        reverse=True
    )
    top = sorted(scored[:num_bullets], key=lambda x: x[0])
    selected = [s for _, s in top]

    if len(selected) < 2:
        return None

    bullets = []
    for sent in selected:
        sent = sent.strip().rstrip('.')
        if not sent: continue
        if len(sent) > 210:
            sent = sent[:210].rsplit(' ', 1)[0] + '…'
        sent = sent[0].upper() + sent[1:]
        bullets.append(f'• {sent}.')

    return '\n'.join(bullets) if len(bullets) >= 2 else None


# ─── Quick test ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    tests = [
        (
            'RBI keeps repo rate unchanged at 6.5% for sixth consecutive time',
            """The Reserve Bank of India (RBI) has kept the repo rate unchanged at 6.5% for the sixth
            consecutive time in its monetary policy review meeting. The Monetary Policy Committee voted
            5:1 to hold the key policy rate. The RBI maintained its stance of withdrawal of accommodation.
            GDP growth for FY26 projected at 6.8%. Retail inflation forecast at 4.5% for Q4 FY26.
            The SDF rate remains at 6.25%. Governor Sanjay Malhotra chaired the meeting held in Mumbai."""
        ),
        (
            'India wins 22 medals at 2026 Asian Winter Games in Harbin',
            """India achieved its best-ever performance at the Asian Winter Games 2026 held in Harbin,
            China, winning 22 medals including 7 gold, 8 silver, and 7 bronze medals.
            Speed skater Aryan Singh became the hero winning 3 gold medals.
            India finished 6th overall in the medal tally.
            China topped with 87 gold medals. Japan and South Korea finished 2nd and 3rd.
            The 2026 Asian Winter Games were held from February 7-14, 2026."""
        ),
    ]

    for h, t in tests:
        result = generate_summary(h, t)
        print(f'\nHEADLINE: {h}')
        if result:
            for line in result.split('\n'):
                print(f'  {line}')
        else:
            print('  RESULT: None — article discarded')
