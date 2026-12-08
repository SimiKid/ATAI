"""
Finds the passages of the RAG documents that fit a question, by BM25.

BM25 ranks a passage by the words it shares with the question: a word counts more when
few passages have it (inverse document frequency) and less each further time it occurs,
and long passages are not favoured. It needs no model, so it answers in milliseconds,
works before the language model has loaded, and its score can be explained word by
word. Legal questions suit it: they tend to use the terms of the law ("high-risk",
"deployer", "administrative fine"), which a word match finds exactly.

Words are compared by a light stem ("fines" and "fine", "prohibited" and "prohibit"),
and the title of the article or chapter counts as part of the passage.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from atai_agent.rag.documents import Passage, Source

# The usual BM25 constants: how fast a repeated word stops adding to the score, and
# how much the length of a passage is evened out.
K1 = 1.4
B = 0.6
# The title of a passage is counted this many times: "Penalties", "Definitions".
HEADING_WEIGHT = 2

_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*|\d+(?:[.,]\d+)*")
# Words that say nothing about the topic of a question.
STOPWORDS = frozenset(
    """
    a an the and or but if of to in on at by for with from as into about over under than
    then that this these those there here it its is are was were be been being am do does
    did done have has had having can could may might must shall should will would not no
    nor so such what which who whom whose when where why how i me my we us our you your he
    him his she her they them their also any all each both more most other some only own
    same very just say says said according tell give please know mean means regarding
    regard
    """.split()
)
# (ending, what replaces it, letters that must remain): the first that fits is used.
_SUFFIXES = (
    ("ations", "ate", 3),
    ("ation", "ate", 3),
    ("ions", "", 4),
    ("ion", "", 4),
    ("ities", "ity", 3),
    ("ies", "y", 3),
    ("ments", "", 5),
    ("ment", "", 5),
    ("ings", "", 3),
    ("ing", "", 3),
    ("ed", "", 3),
    ("es", "", 3),
    ("s", "", 3),
)
# Other names of the same thing, as users write them and as the documents do.
_SYNONYMS = {
    "chatbot": ("interact",),
    "chatbots": ("interact",),
    "deepfake": ("deep", "fake"),
    "deepfakes": ("deep", "fake"),
    "gpai": ("general-purpose",),
    "penalty": ("fine",),
    "penalties": ("fine",),
    "sme": ("smes",),
    "startup": ("start-up",),
    "startups": ("start-up",),
    "police": ("law", "enforcement"),
    "forbidden": ("prohibit",),
    "banned": ("prohibit",),
    "ban": ("prohibit",),
    "allowed": ("prohibit", "permit"),
    # The Regulation speaks of its "application" and its "entry into force" where users
    # ask when it "applies".
    "apply": ("application", "force"),
    "applies": ("application", "force"),
    "applicable": ("application", "force"),
}


def stem(word: str) -> str:
    """A light stem: the plural and the most common verb and noun endings taken off."""
    if len(word) <= 3 or not word[0].isalpha():
        return word
    for suffix, replacement, remaining in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= remaining:
            word = word[: len(word) - len(suffix)] + replacement
            # "permitted" and "permit".
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]
            break
    # "fine" and "fines", "practice" and "practices".
    return word.removesuffix("e") if len(word) > 3 else word


def terms(text: str, expand: bool = False) -> list[str]:
    """The stems of the words of a text that carry meaning; with ``expand``, synonyms too."""
    found = []
    for word in _WORD.findall(text.lower().replace("’", "'")):
        if word in STOPWORDS:
            continue
        found.append(stem(word))
        if "-" in word:
            # "high-risk" is also found by "high risk".
            found.extend(stem(part) for part in word.split("-") if part not in STOPWORDS)
        if expand:
            found.extend(stem(other) for other in _SYNONYMS.get(word, ()))
    return found


@dataclass(frozen=True)
class Hit:
    """A passage found for a question."""

    passage: Passage
    score: float
    # The share of the question's weight that the passage covers, between 0 and 1: how
    # much of what was asked the passage talks about, whatever its length.
    coverage: float


class PassageIndex:
    """The passages with what BM25 needs: the words of each and how rare each word is."""

    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self._counts = [
            Counter(terms(passage.text) + terms(passage.heading) * HEADING_WEIGHT)
            for passage in passages
        ]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average_length = sum(self._lengths) / max(len(self._lengths), 1)
        containing: Counter[str] = Counter()
        self._postings: dict[str, list[int]] = {}
        for position, counts in enumerate(self._counts):
            for term in counts:
                containing[term] += 1
                self._postings.setdefault(term, []).append(position)
        total = len(passages)
        self._idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in containing.items()
        }
        # A word of no passage is as rare as a word can be.
        self._unknown_idf = math.log(1 + (total + 0.5) / 0.5)

    def __len__(self) -> int:
        return len(self.passages)

    def search(self, question: str, source: Source | None = None, limit: int = 5) -> list[Hit]:
        """The ``limit`` best passages for a question, of one document or of all."""
        query = list(dict.fromkeys(terms(question, expand=True)))
        asked = set(terms(question))
        if not query:
            return []
        weight = sum(self._idf.get(term, self._unknown_idf) for term in asked) or 1.0
        scores: dict[int, float] = {}
        covered: dict[int, float] = {}
        for term in query:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for position in self._postings[term]:
                if source is not None and self.passages[position].source is not source:
                    continue
                count = self._counts[position][term]
                length = self._lengths[position] / self._average_length
                gain = idf * count * (K1 + 1) / (count + K1 * (1 - B + B * length))
                scores[position] = scores.get(position, 0.0) + gain
                if term in asked:
                    covered[position] = covered.get(position, 0.0) + idf
        best = sorted(scores, key=lambda position: (-scores[position], position))[:limit]
        return [
            Hit(self.passages[position], scores[position], covered.get(position, 0.0) / weight)
            for position in best
        ]
