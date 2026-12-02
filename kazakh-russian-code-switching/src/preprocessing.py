"""

Two preprocessing methods for Kazakh-Russian code-switched YouTube comments.

1. preprocess_standard()          - language-agnostic baseline
2. CodeSwitchAwarePreprocessor    - normalisation that respects Kazakh letters
                                    + word-level language tagging (K / R / L / U / N)
                                    + code-switching features


"""
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# --------------------------------------------------------------------------
# Shared constants
# --------------------------------------------------------------------------
PLACEHOLDER_RE = re.compile(r"\[(URL|MENTION|EMAIL|PHONE)\]")
REPEAT_RE = re.compile(r"(.)\1{2,}")                 # "оооочень" -> "оочень"
# word = letters (with optional inner - or '), or a number, or <PLACEHOLDER>
TOKEN_RE = re.compile(r"<[A-Z]+>|[^\W\d_]+(?:[-'’][^\W\d_]+)*|\d+")

# letters that exist only in Kazakh (not in Russian)
KAZ_SPECIFIC = set("әғқңөұүһі")

# Informal Kazakh is often typed without the special letters (қазақ -> казак).
# Folding both variants to one form removes this spelling variation.
# (Language tagging is done BEFORE folding, so the "Kazakh letter" signal is kept.)
FOLD_MAP = str.maketrans({
    "ә": "а", "ғ": "г", "қ": "к", "ң": "н", "ө": "о",
    "ұ": "у", "ү": "у", "һ": "х", "і": "и", "ё": "е",
})

# Latin letters typed inside Cyrillic words (homoglyphs): "c" in "cара"
HOMOGLYPHS = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р",
    "x": "х", "y": "у", "k": "к", "m": "м", "t": "т",
})

# Small Russian stop-list (only used if remove_stopwords=True in the baseline)
RU_STOPWORDS = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб
без будто чего раз тоже себе под будет ж тогда кто этот того потому этого
какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
зачем всех никогда можно при наконец два об другой хоть после над больше тот
через эти нас про всего них какая много разве три эту моя впрочем хорошо свою
этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
""".split())


def _script_counts(tok: str):
    cyr = sum("\u0400" <= ch <= "\u04FF" for ch in tok)
    lat = sum(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in tok)
    return cyr, lat


# --------------------------------------------------------------------------
# 1. STANDARD preprocessing  (language-agnostic baseline)
# --------------------------------------------------------------------------
def preprocess_standard(text: str, remove_stopwords: bool = False) -> str:
    """lowercase -> drop placeholders -> drop punctuation -> whitespace tokens.

    If your own baseline from the notebook differs, just replace this function:
    the rest of the framework only needs `str -> str`.
    """
    if not isinstance(text, str):
        return ""
    text = PLACEHOLDER_RE.sub(" ", text)      # [URL], [MENTION], ... removed (before lower-casing!)
    text = text.lower()
    tokens = re.findall(r"\w+", text)         # \w keeps Kazakh letters, drops punctuation
    if remove_stopwords:
        tokens = [t for t in tokens if t not in RU_STOPWORDS]
    return " ".join(tokens)


# --------------------------------------------------------------------------
# 2. CODE-SWITCH-AWARE preprocessing
# --------------------------------------------------------------------------
def normalize_and_tokenize(text: str):
    """Normalise a comment and return (orig_tokens, folded_tokens).

    orig_tokens   : lowercase tokens, Kazakh letters preserved (used for language tagging)
    folded_tokens : same tokens with Kazakh letters folded (used as the text for models)
    Placeholders are kept as <URL>, <MENTION>, <EMAIL>, <PHONE> tokens.
    """
    if not isinstance(text, str):
        return [], []
    text = unicodedata.normalize("NFKC", text)
    text = PLACEHOLDER_RE.sub(lambda m: f" <{m.group(1)}> ", text)
    # lower-case everything except placeholders
    parts = re.split(r"(<[A-Z]+>)", text)
    text = "".join(p if p.startswith("<") and p.endswith(">") and p[1:-1].isupper()
                   else p.lower() for p in parts)
    text = REPEAT_RE.sub(r"\1\1", text)

    orig, folded = [], []
    for tok in TOKEN_RE.findall(text):
        if not tok.startswith("<"):
            cyr, lat = _script_counts(tok)
            if cyr and lat and cyr >= lat:        # homoglyph fix: Latin letters inside a Cyrillic word
                tok = tok.translate(HOMOGLYPHS)
        orig.append(tok)
        folded.append(tok if tok.startswith("<") else tok.translate(FOLD_MAP))
    return orig, folded


class CodeSwitchAwarePreprocessor:
    """Code-switch-aware preprocessing with a learned word-level language tagger.

    fit(texts, langs):
        learns, from comments whose annotated language is KAZ or RUS, which
        (folded) tokens are Kazakh-like vs Russian-like
        (log-odds lexicon + character n-gram Naive Bayes for unseen words).
    transform(texts) -> DataFrame with
        text_csaware : normalised, folded text (placeholders as <URL>, ...)
        lang_seq     : per-token tags, e.g. "K K R R L"
        + numeric code-switching features (see FEATURE_COLUMNS)

    Tags:  K  Kazakh        R  Russian        L  Latin-script (English / translit)
           U  Cyrillic, language unknown / ambiguous (shared words such as "да", "не")
           N  neutral (numbers, placeholders)
    """

    FEATURE_COLUMNS = [
        "n_tok", "p_K", "p_R", "p_L", "p_U",
        "n_switch", "n_switch_KR", "switch_rate", "has_both",
    ]

    def __init__(self, min_count=2, margin=1.0, alpha=0.5, unk_prob=0.75):
        self.min_count = min_count     # min. corpus frequency for a lexicon decision
        self.margin = margin           # min. |log-odds| for a lexicon decision
        self.alpha = alpha             # additive smoothing
        self.unk_prob = unk_prob       # min. NB probability to tag an unseen word
        self.lexicon_ = {}
        self.nb_ = None
        self.vec_ = None

    # ---- fit --------------------------------------------------------------
    def fit(self, texts, langs):
        ck, cr = Counter(), Counter()
        for text, lang in zip(texts, langs):
            if lang not in ("KAZ", "RUS"):
                continue
            _, folded = normalize_and_tokenize(text)
            toks = [t for t in folded if self._is_cyrillic_word(t)]
            (ck if lang == "KAZ" else cr).update(toks)

        vocab = set(ck) | set(cr)
        nk, nr, v = sum(ck.values()), sum(cr.values()), max(len(vocab), 1)
        a = self.alpha
        lex = {}
        for tok in vocab:
            total = ck[tok] + cr[tok]
            if total < self.min_count:
                continue
            llr = np.log((ck[tok] + a) / (nk + a * v)) - np.log((cr[tok] + a) / (nr + a * v))
            if abs(llr) >= self.margin:
                lex[tok] = "K" if llr > 0 else "R"
            else:
                lex[tok] = "U"          # shared / ambiguous word
        self.lexicon_ = lex

        # character n-gram NB over confidently-tagged word types (for unseen words)
        toks = [t for t, tag in lex.items() if tag in ("K", "R") and len(t) > 1]
        if len(toks) >= 20:
            labels = [lex[t] for t in toks]
            weights = [np.log1p(ck[t] + cr[t]) for t in toks]
            self.vec_ = CountVectorizer(analyzer="char_wb", ngram_range=(1, 3))
            X = self.vec_.fit_transform(toks)
            self.nb_ = MultinomialNB(alpha=0.5).fit(X, labels, sample_weight=weights)
        return self

    # ---- word-level tagger ------------------------------------------------
    @staticmethod
    def _is_cyrillic_word(tok):
        return not tok.startswith("<") and any("\u0400" <= c <= "\u04FF" for c in tok)

    def tag_token(self, orig, folded):
        if orig.startswith("<") or orig.isdigit():
            return "N"
        cyr, lat = _script_counts(orig)
        if lat and not cyr:
            return "L"
        if not cyr:
            return "N"
        if any(ch in KAZ_SPECIFIC for ch in orig):      # hard rule: Kazakh-only letter
            return "K"
        if len(folded) <= 1:
            return "U"
        if folded in self.lexicon_:
            return self.lexicon_[folded]
        if self.nb_ is not None:                         # unseen word -> char n-grams
            proba = self.nb_.predict_proba(self.vec_.transform([folded]))[0]
            j = int(np.argmax(proba))
            if proba[j] >= self.unk_prob:
                return self.nb_.classes_[j]
        return "U"

    # ---- transform --------------------------------------------------------
    def transform_one(self, text):
        orig, folded = normalize_and_tokenize(text)
        tags = [self.tag_token(o, f) for o, f in zip(orig, folded)]
        lang_tokens = [t for t in tags if t in ("K", "R", "L")]
        n_lang = len(lang_tokens)
        n_switch = sum(a != b for a, b in zip(lang_tokens, lang_tokens[1:]))
        kr = [t for t in tags if t in ("K", "R")]
        n_switch_kr = sum(a != b for a, b in zip(kr, kr[1:]))
        n_tok = max(len(tags), 1)
        feats = {
            "text_csaware": " ".join(folded),
            "lang_seq": " ".join(tags),
            "n_tok": len(tags),
            "p_K": tags.count("K") / n_tok,
            "p_R": tags.count("R") / n_tok,
            "p_L": tags.count("L") / n_tok,
            "p_U": tags.count("U") / n_tok,
            "n_switch": n_switch,                 # K/R/L switches
            "n_switch_KR": n_switch_kr,           # Kazakh <-> Russian switches only
            "switch_rate": n_switch / n_tok,      # predicted code-switch density
            "has_both": int(n_switch_kr > 0 or (("K" in tags) and ("R" in tags))),
        }
        return feats

    def transform(self, texts) -> pd.DataFrame:
        return pd.DataFrame([self.transform_one(t) for t in texts])

    def fit_transform(self, texts, langs):
        return self.fit(texts, langs).transform(texts)


if __name__ == "__main__":
    demo = [
        "Сара с каждым годом всё краше и краше",
        "Аңсағанды, құрту керек, қызық персона емес",
        "Авакадо знает сәбіз не знает, вот чудак.",
        "cozy, autumnal vlog так прекрасно передали эту атмосферу [URL]",
    ]
    for t in demo:
        print(t, "->", preprocess_standard(t))
        print("  csaware:", normalize_and_tokenize(t)[1])
