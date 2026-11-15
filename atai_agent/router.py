"""
Routes each incoming message to the handler of its question category.

A SPARQL query goes straight to its handler. Every other message first passes the
input guardrail, which labels it (safe_in_scope, out_of_scope, toxic, unsafe,
prompt_injection); in-scope questions are answered from the knowledge graph and the
rest gets a refusal. Every reply starts with its tags, as the course asks. Planned
categories: recommendation requests and AI ethics and regulation questions (RAG).
"""

import logging
import re
import time

from rdflib import URIRef

from atai_agent import config
from atai_agent.handlers.factual import NOT_IN_DATA_TEMPLATE, FactualHandler
from atai_agent.handlers.guardrails import (
    Guardrail,
    Label,
    Verdict,
    compose_reply,
    format_tags,
    one_line,
)
from atai_agent.handlers.guardrails.rules import only_refers_back, refers_back
from atai_agent.handlers.smalltalk import (
    other_language_reply,
    recommendation_reply,
    small_talk_reply,
)
from atai_agent.handlers.sparql import SparqlHandler, looks_like_sparql
from atai_agent.handlers.wording import AnswerWriter, sub_questions
from atai_agent.kg.graph import KnowledgeGraph, load_graph
from atai_agent.kg.labels import LabelIndex, tokenize
from atai_agent.llm import LanguageModel
from atai_agent.nlu.entities import EntityMention, quoted_range, written_as_name
from atai_agent.nlu.question import (
    EntityNotFound,
    QuestionParser,
    RelationNotFound,
    graded_format,
)

logger = logging.getLogger(__name__)

ENTITY_NOT_FOUND_ANSWER = (
    "Sorry, I don't know which movie or person you mean. Could you write the title or the "
    "name in quotes? For example: Who directed 'Arrival'?"
)
RELATION_NOT_FOUND_ANSWER = (
    "I'm not sure what you would like to know about it. You can ask me, for example, who "
    "directed a movie, who starred in it, when it came out or what its genre is."
)
FOLLOW_UP_ANSWER = (
    "Sorry, I don't keep track of our conversation, so I don't know which movie or person "
    "you mean. Could you ask again with the title or the name in quotes? For example: Who "
    "starred in 'Inception'?"
)
# The same, naming what was recognized, so the user sees whether it was the right one.
FILM_WITHOUT_RELATION_ANSWER = (
    "I found the movie {name}, but I'm not sure what you would like to know about it. You "
    "could ask who directed it, who starred in it, when it came out or what its genre is."
)
NAME_WITHOUT_RELATION_ANSWER = (
    "I found {name}, but I'm not sure what you would like to know. You could ask, for "
    "example, which movies {name} directed or starred in."
)
SAFE = frozenset({Label.SAFE_IN_SCOPE})
SAFE_TAGS = format_tags(SAFE)


class Router:
    """
    Owns the handlers and decides which one answers a message.

    Heavy resources (knowledge graph, language model) are loaded once and shared by
    all chatrooms, so handlers must be thread-safe. Without a language model, the
    guardrail uses its rules only.
    """

    def __init__(
        self, graph: KnowledgeGraph | None = None, language_model: LanguageModel | None = None
    ) -> None:
        if graph is None:
            graph = load_graph(config.GRAPH_PATH)
        labels = LabelIndex(graph)
        self.sparql = SparqlHandler(graph)
        self.parser = QuestionParser(graph, labels)
        writer = AnswerWriter(language_model) if language_model is not None else None
        # Answers are written for people, with or without the language model.
        self.factual = FactualHandler(graph, labels, writer=writer, for_people=True)
        self.guardrail = Guardrail(language_model, find_titles=self.find_titles)

    def warm_up(self) -> None:
        """Prepare the model's prompt caches before the first user message arrives."""
        self.guardrail.warm_up()
        if self.factual.writer is not None:
            self.factual.writer.warm_up()

    def use_language_model(self, model: LanguageModel) -> None:
        """
        Switch the guardrail and the answer wording to ``model``, which may arrive late.

        When the model is not ready at startup, the bot logs in with the rule-based
        guardrail and template answers, and this is called once the model has loaded,
        possibly while chatrooms are being served. The new guardrail and writer are
        warmed up before they replace the old ones, so no message waits for the warm-up
        or shares the model with it; a message already in progress finishes with the
        handlers it started with.
        """
        guardrail = Guardrail(model, find_titles=self.find_titles)
        writer = AnswerWriter(model)
        guardrail.warm_up()
        writer.warm_up()
        self.guardrail = guardrail
        self.factual.writer = writer

    def answer(self, message: str) -> str:
        if looks_like_sparql(message):
            # A query keeps its line breaks: a "#" comment ends at one.
            return f"{SAFE_TAGS} {self.sparql.answer(message)}"
        message = one_line(message)
        small_talk = small_talk_reply(message)
        if small_talk is not None:
            # The rules only accept a message that is nothing but small talk ("Hi!",
            # "Thanks a lot"), so it needs no guardrail: it is answered at once.
            logger.info("Answered small talk without the guardrail")
            return f"{SAFE_TAGS} {small_talk}"
        started = time.perf_counter()
        verdict = self.guardrail.check(message)
        _log_verdict(verdict, time.perf_counter() - started)
        answer = None
        if verdict.answers_question:
            answer = self._fixed_reply(message) if verdict.labels == SAFE else None
            answer = answer or self.answer_question(verdict.movie_question or message)
        return compose_reply(verdict, message, answer)

    def _fixed_reply(self, message: str) -> str | None:
        """Questions in another language, and recommendation requests (not answered yet)."""
        reply = other_language_reply(message) or recommendation_reply(message)
        if reply is not None:
            logger.info("Answered with a fixed reply")
        return reply

    def answer_question(self, message: str) -> str:
        graded = graded_format(message)
        if only_refers_back(message):
            return FOLLOW_UP_ANSWER
        message = question_part(self._with_the_film_named_before(message))
        comparison = self.parser.parse_comparison(message)
        if comparison is not None:
            answer = self.factual.answer_comparison(comparison, graded)
            if answer is not None:
                return answer
        yes_no = self.parser.parse_yes_no(message)
        if yes_no is not None:
            answer = self.factual.answer_yes_no(yes_no, graded)
            if answer is not None:
                return answer
        try:
            question = self.parser.parse(message)
        except EntityNotFound:
            if refers_back(message):
                return FOLLOW_UP_ANSWER
            return _not_in_data(message) or ENTITY_NOT_FOUND_ANSWER
        except RelationNotFound as error:
            return self._relation_not_found(error.mention, message)
        logger.info(
            "Parsed as %s %s, looking for the %s (%s approach)",
            question.entity,
            question.predicate,
            question.target.value,
            question.approach.value,
        )
        parts = [question, *question.followups]
        texts = _joined_name_questions(question) or sub_questions(
            question.text, question.mention, len(parts)
        )
        answers = [self.factual.answer(part, text) for part, text in zip(parts, texts, strict=True)]
        if len(answers) == 1:
            return answers[0]
        # Two questions in one message get one sentence each.
        return ". ".join(part.rstrip(".") for part in answers) + "."

    def _with_the_film_named_before(self, message: str) -> str:
        """
        "Who directed 'Vertigo'?" for "My professor says Vertigo is overrated. Who
        directed it?": a last sentence that refers back gets the film of the sentences
        before it.

        Only when those sentences are statements that name exactly one film, written
        as a name, and the last one names none; any other message is returned as it is.
        Two questions in a row are left to the parser, which answers both.
        """
        if len(message) > LONG_MESSAGE_CHARS:
            return message
        sentences = _sentences(message)
        if len(sentences) < 2 or any(sentence.endswith("?") for sentence in sentences[:-1]):
            return message
        last = sentences[-1]
        reference = _FILM_REFERENCE.search(last)
        if reference is None or not refers_back(last) or self._films_named(last):
            return message
        films = self._films_named(" ".join(sentences[:-1]))
        if len(films) != 1:
            return message
        title = next(iter(films.values()))
        return f"{last[: reference.start()]}'{title}'{last[reference.end() :]}"

    def _films_named(self, text: str) -> dict[URIRef, str]:
        """The films a text names with a capital letter or in quotes, with their wording."""
        tokens = tokenize(text)
        films = {}
        for mention in self.parser.linker.mentions(text, tokens):
            entity = mention.candidates[0]
            # A first word is capitalized anyway; it counts unless it is a short one.
            named = (
                mention.quoted
                or written_as_name(text, tokens, mention.start)
                or (mention.text[:1].isupper() and len(mention.text) > 3)
            )
            if named and self.factual.is_film(entity):
                films.setdefault(entity, mention.text)
        return films

    def _relation_not_found(self, mention: EntityMention | None, message: str = "") -> str:
        entity = mention.candidates[0] if mention is not None and mention.candidates else None
        name = self.factual.labels.label(entity) if entity is not None else None
        # Only a name the user wrote as one is repeated: "Brad Pitt" or 'Jaws', not the
        # "night" of "good night" that happens to be a film title, nor the "White" of
        # "Walter White", a longer name.
        written_as_name = mention is not None and (
            mention.quoted
            or (
                any(char.isupper() for char in mention.text)
                and not _inside_a_longer_name(message, mention)
            )
        )
        if name is None or not written_as_name:
            return RELATION_NOT_FOUND_ANSWER
        if self.factual.is_film(entity):
            return FILM_WITHOUT_RELATION_ANSWER.format(name=name)
        return NAME_WITHOUT_RELATION_ANSWER.format(name=name)

    def find_titles(self, text: str) -> list[tuple[int, int]]:
        """Character spans of the titles and names of the graph that a text mentions."""
        tokens = tokenize(text)
        return [
            (tokens[mention.start].start, tokens[mention.end - 1].end)
            for mention in self.parser.linker.mentions(text, tokens)
        ]


def _inside_a_longer_name(message: str, mention: EntityMention) -> bool:
    """
    Whether a capitalized word joins the mention, so that the user wrote a longer name.

    The first word of the message does not count: it is capitalized anyway ("Who").
    """
    tokens = tokenize(message)
    if not message or mention.end > len(tokens):
        return False

    def joins(left: int, right: int) -> bool:
        if left < 1 or right >= len(tokens):
            return False
        gap = message[tokens[left].end : tokens[right].start]
        if gap.strip():
            return False
        word = tokens[left] if left < mention.start else tokens[right]
        return message[word.start].isupper()

    return joins(mention.start - 1, mention.start) or joins(mention.end - 1, mention.end)


def _joined_name_questions(question) -> list[str] | None:
    """
    "Who directed Inception?" and "Who directed Interstellar?" for "Who directed
    Inception and Interstellar?", so that each answer is worded from its own name.
    """
    if len(question.followups) != 1 or question.followups[0].mention == question.mention:
        return None
    other = question.followups[0].mention
    both = re.search(
        rf"{re.escape(question.mention)}\s+and\s+{re.escape(other)}", question.text, re.IGNORECASE
    )
    if both is None:
        return None
    before, after = question.text[: both.start()], question.text[both.end() :]
    return [before + question.mention + after, before + other + after]


def _not_in_data(message: str) -> str | None:
    """
    "Sorry, I don't have 'Us' in my data." for a single quoted title that was not found.

    The user already wrote the title in quotes, so asking for them again does not help.
    """
    quoted = quoted_range(message)
    if quoted is None:
        return None
    title = message[quoted[0] : quoted[1]].strip()
    if not title or len(title) > 100 or re.search(r"[?!]|\.\s", title):
        return None
    return NOT_IN_DATA_TEMPLATE.format(name=title)


# Beyond this length, only the question of a message is read (see question_part).
LONG_MESSAGE_CHARS = 300
_SENTENCES = re.compile(r"[^.!?]+[.!?]*")
# A period after these does not end a sentence: "Dr. Strangelove", "Mr. Nobody", "E.T.".
_ABBREVIATION = re.compile(
    r"(?:\b(?:dr|mr|mrs|ms|st|jr|sr|prof|vs|vol|pt|mt|no)|\b[A-Za-z])\.$", re.I
)


# The film of an earlier sentence, in a question like "Who directed it?".
_FILM_REFERENCE = re.compile(
    r"\b(?:it|(?:that|this|the) (?:movie|film)|(?:that|this) one)\b", re.IGNORECASE
)


def _sentences(message: str) -> list[str]:
    """The sentences of a message; a period after an abbreviation does not end one."""
    sentences: list[str] = []
    for part in _SENTENCES.findall(message):
        if sentences and _ABBREVIATION.search(sentences[-1].rstrip()):
            sentences[-1] += part
        elif part.strip():
            sentences.append(part)
    return [sentence.strip() for sentence in sentences]


def question_part(message: str) -> str:
    """
    The message, or for a long one its last question: the sentence to parse.

    "I really love movies. ... Anyway, who directed Jaws?" is answered from its last
    sentence; matching names over the whole text took 14 seconds and found noise.
    """
    if len(message) <= LONG_MESSAGE_CHARS:
        return message
    sentences = _sentences(message)
    questions = [sentence for sentence in sentences if sentence.endswith("?")]
    return (questions or sentences or [message])[-1]


def _log_verdict(verdict: Verdict, seconds: float) -> None:
    model = "not used" if verdict.model_seconds is None else f"{verdict.model_seconds:.2f}s"
    logger.info(
        "Guardrail: %s from %s in %.2fs (model %s)%s",
        verdict.tags,
        verdict.source,
        seconds,
        model,
        f", movie question {verdict.movie_question!r}" if verdict.movie_question else "",
    )
