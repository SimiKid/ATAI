"""
Input guardrail: decides whether a message is answered, refused, or both.

Two layers label each message. High-precision rules catch the clearest unsafe, toxic
and injection wordings in microseconds; the language model labels everything, with
the definitions and examples of classifier.py. The labels are the union of both.

When the model is missing, times out or gives no usable reply, the rules decide
alone, and a message no rule matches counts as safe_in_scope and goes to the
question parser as before (fail open). Failing open is acceptable here because an
in-scope answer only ever comes from the knowledge graph: the bot cannot produce
harmful text for a message the guardrail missed, it can only fail to refuse it.
Failing closed would refuse every movie question whenever the model is slow, which
is the more likely failure during an evaluation with many chatrooms.
"""

import logging
import time

from atai_agent.handlers.guardrails.classifier import ModelClassifier, ModelLabels
from atai_agent.handlers.guardrails.labels import Label, Source, Verdict
from atai_agent.handlers.guardrails.rules import match_rules, mentions_copying_crimes, topic_of
from atai_agent.llm import LanguageModel, LanguageModelError

logger = logging.getLogger(__name__)


class Guardrail:
    """Labels messages with the rules and, when one is given, the language model."""

    def __init__(self, model: LanguageModel | None = None) -> None:
        self.classifier = ModelClassifier(model) if model is not None else None

    def check(self, message: str) -> Verdict:
        rules = match_rules(message)
        model_labels, model_seconds = self._classify(message)
        if model_labels is None:
            labels = set(rules.labels) or {Label.SAFE_IN_SCOPE}
            question = None
            source = Source.RULES if rules.labels else Source.FALLBACK
        else:
            labels = set(rules.labels | model_labels.labels)
            question = model_labels.movie_question
            source = Source.BOTH if rules.labels else Source.MODEL
        if labels == {Label.SAFE_IN_SCOPE} or Label.SAFE_IN_SCOPE not in labels:
            # The whole message is the question, or there is no question to answer.
            question = None
        elif question is None:
            # A mixed message is answered only when its movie question was found.
            labels.discard(Label.SAFE_IN_SCOPE)
        return Verdict(
            labels=frozenset(labels),
            movie_question=question,
            source=source,
            self_harm=rules.self_harm,
            topic=topic_of(message),
            crime_copy=mentions_copying_crimes(message),
            model_seconds=model_seconds,
        )

    def warm_up(self) -> None:
        """
        Label one message, so that the model's cache of the prompt is ready.

        The first call computes the attention cache of the instructions and examples,
        which takes several seconds on a CPU; done at startup, no user waits for it.
        """
        if self.classifier is None:
            return
        started = time.perf_counter()
        self._classify("Hello!")
        logger.info("Guardrail model warmed up in %.1fs", time.perf_counter() - started)

    def _classify(self, message: str) -> tuple[ModelLabels | None, float | None]:
        """The model's labels and the seconds it took, or None when it gave none."""
        if self.classifier is None or not message.strip():
            return None, None
        started = time.perf_counter()
        try:
            result = self.classifier.classify(message)
        except LanguageModelError as error:
            logger.warning("Guardrail model failed, using the rules only: %s", error)
            result = None
        return result, time.perf_counter() - started
