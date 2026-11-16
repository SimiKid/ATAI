"""Factual answers: a parsed question becomes a SPARQL query on the knowledge graph."""

import logging
import re

from rdflib import XSD, Literal, URIRef
from rdflib.plugins.sparql import prepareQuery
from rdflib.query import Result

from atai_agent import config
from atai_agent.handlers.sentences import (
    LINK_PREFERENCE,
    PHRASES,
    RELATION_NAMES,
    RELEASE_DATE,
    head_sentence,
    tail_sentence,
)
from atai_agent.handlers.wording import AnswerWriter, asks_yes_or_no
from atai_agent.kg.graph import KnowledgeGraph, QueryTimeout, time_limit
from atai_agent.kg.labels import (
    GENRE,
    HUMAN,
    INSTANCE_OF,
    LabelIndex,
    normalize,
    subclasses,
)
from atai_agent.nlu.question import (
    BOX_OFFICE,
    PUBLICATION_DATE,
    RATING,
    Comparison,
    Filter,
    Ordering,
    ParsedQuestion,
    Target,
    ValueCondition,
    YearCondition,
    YesNoQuestion,
    release_year,
)

logger = logging.getLogger(__name__)

TIME_LIMIT_SECONDS = 10.0
MAX_ANSWERS = config.MAX_ANSWERS
# Answers written for a person: a list of up to MAX_LISTED names is given in full, a
# longer one names its LISTED_BEFORE_COUNT best-known answers and counts the others.
MAX_LISTED = 10
LISTED_BEFORE_COUNT = 8

ANSWER_TEMPLATE = "The factual answer is: {}"
# Replies without an answer say honestly what is missing and suggest a rephrasing; the
# most common cause is a title or name that was matched to the wrong entity.
NO_ANSWER_TEMPLATE = (
    "Sorry, I don't have the {relation} of {entity} in my data. If you meant another title "
    "or person, try writing the name in quotes."
)
NO_HEAD_ANSWER_TEMPLATE = (
    "Sorry, I don't know of anything with {entity} as {relation}. If you meant someone or "
    "something else, try writing the name in quotes."
)
NONE_LEFT_TEMPLATE = (
    "None of the {count} I found for {entity} ({relation}) match the rest of your question."
)
NO_SELECTION_TEMPLATE = (
    "Sorry, I couldn't find any movie {conditions} in my data. You could try another year or value."
)
NO_VALUE_TEMPLATE = "I have no {value} for {names} in my knowledge graph."
YES_TEMPLATE = "Yes, {value} is the {relation} of {entity}."
NO_TEMPLATE = "No, {value} is not the {relation} of {entity}."
NO_WITH_ACTUAL_TEMPLATE = "No, {value} is not the {relation} of {entity}. It is {actual}."
NO_LINK_TEMPLATE = "No, I could not find a link between {entity} and {value} in my knowledge graph."
HAS_TEMPLATE = "Yes, the {relation} of {entity} is {actual}."
HAS_NOT_TEMPLATE = "No, I have no {relation} for {entity} in my knowledge graph."
# When the graph names the entity of a question otherwise than the user did.
CLOSEST_LEAD = "I don't have '{name}' in my data; the closest I have is {shown}. "
CORRECTION_LEAD = "If you mean {shown}: "
NOT_IN_DATA_TEMPLATE = "Sorry, I don't have '{name}' in my data."
# A yes/no question whose second name was not recognized ("Did Steven direct
# Inception?") gets the graph's answer, without a yes or a no that the graph cannot back.
STATEMENT_TEMPLATE = "The {relation} of {entity} is {answer}."
CANNOT_CONFIRM_TEMPLATE = (
    "I can't confirm that: none of the works I have with {person} as {relation} matches "
    "your question."
)
# "Who is the main character of Joker?": the graph has the characters, not the lead one.
MAIN_CHARACTER_TEMPLATE = (
    "My data does not say which character is the main one. The characters of {entity} in my "
    "data include {characters}."
)
CHARACTERS = URIRef("http://www.wikidata.org/prop/direct/P674")
CAST_MEMBER = URIRef("http://www.wikidata.org/prop/direct/P161")
BASED_ON = URIRef("http://www.wikidata.org/prop/direct/P144")
# How the kind of a film's source reads in "based on the book of the same name".
_SOURCE_KINDS = {
    "literary work": "book",
    "written work": "book",
    "novel": "novel",
    "short story": "short story",
    "play": "play",
    "dramatico-musical work": "stage work",
    "musical": "musical",
    "opera": "opera",
    "film": "film",
    "animated film": "film",
    "television series": "TV series",
    "comic book": "comic",
    "comics": "comic",
    "video game": "video game",
}
_MAIN_ROLE = re.compile(
    r"\b(?:main|lead(?:ing)?|central|principal)\s+(?:character|role|hero)s?\b|\bprotagonists?\b",
    re.IGNORECASE,
)
_TAG_WORDS = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")
# The end of a sentence that another one follows.
_SENTENCE_BREAK = re.compile(r"[.!?]\s+\S")
_WHEN = {"=": "in {}", "<": "before {}", ">": "after {}", "range": "between {} and {}"}
# How a bound on a value reads in an answer: "with a rating above 9.9".
_BOUND_PHRASES = {RATING: "with a rating {}", PUBLICATION_DATE: "released {}"}
_NUMBER_BOUNDS = {
    "<": "below {}",
    "<=": "of at most {}",
    ">": "above {}",
    ">=": "of at least {}",
    "=": "of {}",
    "!=": "other than {}",
}
_DATE_BOUNDS = {
    "<": "before {}",
    "<=": "on or before {}",
    ">": "after {}",
    ">=": "on or after {}",
    "=": "on {}",
    "!=": "on another day than {}",
}
TIMEOUT_ANSWER = (
    "Sorry, that took me too long to look up. Could you ask a more specific question, for "
    "example with the exact title in quotes?"
)
# Names of the values that films are ranked by, for answers that lack them.
_VALUE_NAMES = {RATING: "rating", BOX_OFFICE: "box office"}
# The natural answer to a comparison, per ordering predicate and direction.
_COMPARISON_SENTENCES = {
    (PUBLICATION_DATE, False): "{winner} came out first",
    (PUBLICATION_DATE, True): "{winner} came out more recently",
    (RATING, True): "{winner} has the higher rating",
    (RATING, False): "{winner} has the lower rating",
    (BOX_OFFICE, True): "{winner} made more money at the box office",
    (BOX_OFFICE, False): "{winner} made less money at the box office",
}

# One query per shape of single-hop question. ?entity and ?predicate are bound to the
# parsed entity and predicate when the query runs.
TAIL_QUERY = "SELECT DISTINCT ?answer WHERE { ?entity ?predicate ?answer . }"
HEAD_QUERY = "SELECT DISTINCT ?answer WHERE { ?answer ?predicate ?entity . }"


class FactualHandler:
    """
    Answers a parsed question with a SPARQL query and lists every answer found.

    The queries are parsed once; each question only binds its entity and predicate,
    so a message can never change the structure of the query. Filters and
    superlatives are applied to the answers in Python afterwards.
    """

    def __init__(
        self,
        graph: KnowledgeGraph,
        labels: LabelIndex,
        time_limit_seconds: float = TIME_LIMIT_SECONDS,
        writer: AnswerWriter | None = None,
        for_people: bool = False,
    ) -> None:
        self.graph = graph
        self.labels = labels
        self.time_limit_seconds = time_limit_seconds
        # Words answers as natural sentences; without it, answers use the template.
        self.writer = writer
        # Answers written for a person even without a writer (see "natural").
        self.for_people = for_people
        self.film_classes = labels.film_classes
        self._subclasses: dict[URIRef, frozenset[URIRef]] = {}
        self._queries = {
            Target.TAIL: prepareQuery(TAIL_QUERY),
            Target.HEAD: prepareQuery(HEAD_QUERY),
        }

    def answer(
        self,
        question: ParsedQuestion,
        wording_question: str | None = None,
        found: list[URIRef | Literal] | None = None,
    ) -> str:
        """
        The answer to a parsed question, worded as a sentence when a writer is set.

        ``wording_question`` is the part of the message the answer belongs to (see
        wording.sub_questions); without it, the whole question text is used. The answers
        found in the graph are added to ``found`` when it is given.
        """
        try:
            with time_limit(self.time_limit_seconds):
                terms = self.lookup(question)
        except QueryTimeout:
            logger.warning("Factual query stopped after %.0fs.", self.time_limit_seconds)
            return TIMEOUT_ANSWER
        if found is not None:
            found.extend(terms)
        text = wording_question or question.text
        natural = self.natural(question.graded)
        lead = ""
        if natural and question.entity is not None:
            text, lead = self._name_the_entity(question, text)
            if not terms and question.name_change == "closest":
                return NOT_IN_DATA_TEMPLATE.format(name=question.named_as)
        if question.count:
            count = len(terms)
            template = (
                self._count_sentence(question, count) if natural else ANSWER_TEMPLATE.format(count)
            )
            return lead + self._worded(question, text, [str(count)], template)
        if not terms:
            return self._no_answer(question)
        if natural and question.predicate == CHARACTERS and _MAIN_ROLE.search(text):
            # The graph lists the characters without saying which one leads, and the
            # first of the list is only the best known.
            return lead + MAIN_CHARACTER_TEMPLATE.format(
                entity=self._shown(question.entity), characters=join_answers(self._plain_all(terms))
            )
        if natural and question.predicate == BASED_ON and len(terms) == 1:
            sentence = self._source_of_the_same_name(question.entity, terms[0])
            if sentence:
                return lead + sentence
        if natural:
            template = self._sentence(question, terms)
        else:
            template = ANSWER_TEMPLATE.format(join_answers(self._render_all(terms)))
        names = self._display_names(terms)
        if natural and asks_yes_or_no(text) and question.entity is not None:
            if question.target is Target.TAIL:
                reply = self._yes_no_without_second_name(question, terms, names)
            else:
                reply = self._yes_no_about_works(question, terms)
            if reply is not None:
                return lead + reply
        return lead + self._worded(question, text, names, template)

    def _sentence(self, question: ParsedQuestion, terms: list[URIRef | Literal]) -> str:
        """
        The answer as a fixed sentence for a person, when the model does not word it.

        "Jaws was directed by Steven Spielberg.", "Steven Spielberg directed Jaws, ...".
        A question that selects or ranks ("the oldest movie by ...") gets "The answer is
        ...", as the plain relation would not say why these answers were chosen.
        """
        listed = join_answers(self._plain_all(terms))
        if question.entity is None:
            return f"Here is what I found: {listed}."
        if question.ordering or question.year or question.thresholds:
            return f"The answer is {listed}."
        entity = self._shown(question.entity)
        single = self._plain(terms[0]) if len(terms) == 1 else ""
        if question.target is Target.TAIL:
            sentence = tail_sentence(question.predicate, entity, listed, single)
        else:
            sentence = head_sentence(question.predicate, entity, listed)
        if sentence:
            return sentence
        relation = self._relation_name(question.predicate, natural=True)
        if question.target is Target.TAIL and single:
            return STATEMENT_TEMPLATE.format(relation=relation, entity=entity, answer=single)
        if question.target is Target.TAIL:
            return f"Here is what I have for the {relation} of {entity}: {listed}."
        return f"Here is what I have with {entity} as {relation}: {listed}."

    def _count_sentence(self, question: ParsedQuestion, count: int) -> str:
        if question.entity is None:
            return f"I count {count} in my data."
        entity = self._shown(question.entity)
        phrase = PHRASES.get(question.predicate)
        if question.target is Target.HEAD and phrase is not None and phrase.head is not None:
            return f"{entity} {phrase.head} {count} {'film' if count == 1 else 'films'}."
        relation = self._relation_name(question.predicate, natural=True)
        return f"I count {count} in my data for the {relation} of {entity}."

    def _yes(self, predicate: URIRef, value, entity, natural: bool) -> str:
        """The yes to a link from ``entity`` to ``value`` through ``predicate``."""
        name = self._plain if natural else self.render
        phrase = PHRASES.get(predicate) if natural else None
        if phrase is not None and phrase.head is not None and not self.is_film(value):
            return f"Yes, {name(value)} {phrase.head} {self._shown(entity)}."
        if phrase is not None:
            return f"Yes, {self._shown(entity)} {phrase.tail} {name(value)}."
        return YES_TEMPLATE.format(
            value=name(value), relation=self._relation_name(predicate, natural), entity=name(entity)
        )

    def _no_with_actual(self, predicate: URIRef, value, entity, actual, natural: bool) -> str:
        """The no to a link from ``entity`` to ``value``, with the graph's actual values."""
        name = self._plain if natural else self.render
        names = self._plain_all if natural else self._render_all
        if natural:
            shown = self._plain(entity) if predicate == RELEASE_DATE else self._shown(entity)
            single = self._plain(actual[0]) if len(actual) == 1 else ""
            sentence = tail_sentence(predicate, shown, join_answers(names(actual)), single)
            if sentence:
                return f"No, {sentence}"
        return NO_WITH_ACTUAL_TEMPLATE.format(
            value=name(value),
            relation=self._relation_name(predicate, natural),
            entity=name(entity),
            actual=join_answers(names(actual)),
        )

    def _name_the_entity(self, question: ParsedQuestion, text: str) -> tuple[str, str]:
        """
        The question text with the entity under its own name, and a lead for the answer.

        An answer is worded from the entity's label, with the year of a film whose title
        other entities share ("Titanic (1953)"), never from the user's words: these may
        name something the graph does not have ("Killers of the Flower Moon", matched to
        "Killers"). The lead says so when the names differ.
        """
        # A release date already says the year.
        shown = (
            self._plain(question.entity)
            if question.predicate == RELEASE_DATE
            else self._shown(question.entity)
        )
        written = question.named_as or question.mention
        if written:
            text = _replace_once(text, written, shown)
        if question.name_change == "closest":
            return text, CLOSEST_LEAD.format(name=question.named_as, shown=shown)
        if question.name_change == "correction":
            return text, CORRECTION_LEAD.format(shown=shown)
        return text, ""

    def _shown(self, entity: URIRef) -> str:
        """
        The label of an entity, with the year for a film whose title another film has.

        "Halloween (1978)" tells the remakes apart; a novel or a soundtrack of the same
        name does not need it.
        """
        label = self._plain(entity)
        if not self.is_film(entity):
            return label
        namesakes = [
            other
            for other in self.labels.entities(normalize(label))
            if other != entity and self.is_film(other) and self.labels.label(other) == label
        ]
        if not namesakes:
            return label
        years = sorted(release_year(date) for date in self._dates(entity) if release_year(date))
        return f"{label} ({years[0]})" if years else label

    def _yes_no_without_second_name(
        self, question: ParsedQuestion, terms: list[URIRef | Literal], names: list[str]
    ) -> str | None:
        """
        "Did Sofia direct The Virgin Suicides?", where the yes/no parser found no person.

        The words left over from the question name one of the answers when each of
        them is a whole word of its label ("Sofia" of "Sofia Coppola", but not "Chris"
        of "Christopher Nolan"): the answer is then a yes. Otherwise the graph's answer
        is stated without a yes or a no, since the name may be of someone the graph does
        not know. Several answers without a match keep the template.
        """
        named = self._answer_named_by(question.left_over_words, terms)
        if named is not None:
            return self._yes(question.predicate, named, question.entity, natural=True)
        if len(names) == 1:
            entity = self._shown(question.entity)
            sentence = tail_sentence(question.predicate, entity, names[0], names[0])
            relation = self._relation_name(question.predicate, natural=True)
            return sentence or STATEMENT_TEMPLATE.format(
                relation=relation, entity=entity, answer=names[0]
            )
        return None

    def _yes_no_about_works(
        self, question: ParsedQuestion, terms: list[URIRef | Literal]
    ) -> str | None:
        """
        "Did Cameron direct Avatar?", read as the films of James Cameron.

        The answer is a yes when the words left over name one of the films; otherwise
        the bot says it cannot confirm, rather than listing the person's films.
        """
        if not question.left_over_words:
            return None
        relation = self._relation_name(question.predicate, natural=True)
        person = self._plain(question.entity)
        named = self._answer_named_by(question.left_over_words, terms)
        if named is not None:
            return self._yes(question.predicate, question.entity, named, natural=True)
        works = self._works_named_by(question)
        if works and not any(
            self._labelled(self.graph.objects(work, question.predicate)) for work in works
        ):
            # "Did George direct Star Wars?": the work has no director at all, which
            # matters more than whoever "George" is.
            return HAS_NOT_TEMPLATE.format(relation=relation, entity=self._shown(works[0]))
        return CANNOT_CONFIRM_TEMPLATE.format(person=person, relation=relation)

    def _source_of_the_same_name(self, film: URIRef, source: URIRef | Literal) -> str:
        """
        "Fight Club is based on the book of the same name." when the source has the
        film's title: "Fight Club is based on Fight Club." reads as if it were itself.
        """
        if not isinstance(source, URIRef):
            return ""
        title = self.labels.label(film)
        if not title or self.labels.label(source) != title:
            return ""
        kinds = (self.labels.label(kind) for kind in self.graph.objects(source, INSTANCE_OF))
        kind = next((_SOURCE_KINDS[k] for k in kinds if k in _SOURCE_KINDS), None)
        if kind is None:
            return f"{self._shown(film)} is based on {title}, which has the same name."
        return f"{self._shown(film)} is based on the {kind} of the same name."

    def _works_named_by(self, question: ParsedQuestion) -> list[URIRef]:
        """
        The works (not people) named by words of the question that take in all the
        left-over words, when they are written as a name: "Star Wars" in "Did George
        direct Star Wars?", where "star" was also read as a relation word.
        """
        left_over = set(question.left_over_words)
        words = normalize(question.text).split()
        if not left_over or not left_over <= set(words):
            return []
        spans = sorted(
            ((i, j) for i in range(len(words)) for j in range(i + 1, len(words) + 1)),
            key=lambda span: span[0] - span[1],
        )
        for i, j in spans:
            if not left_over <= set(words[i:j]):
                continue
            works = [
                entity
                for entity in self.labels.entities(" ".join(words[i:j]))
                if (entity, INSTANCE_OF, HUMAN) not in self.graph
            ]
            pattern = r"\b" + r"\W+".join(re.escape(word) for word in words[i:j]) + r"\b"
            written = re.search(pattern, question.text, re.IGNORECASE)
            if works and written is not None and written.group()[:1].isupper():
                return works
        return []

    def _answer_named_by(
        self, words: tuple[str, ...], terms: list[URIRef | Literal]
    ) -> URIRef | None:
        """The answer whose label has all ``words`` as whole words, the closest one first."""
        if not words:
            return None
        matches = []
        for term in terms:
            label = self.labels.label(term) if isinstance(term, URIRef) else None
            tokens = normalize(label).split() if label else []
            if tokens and set(words) <= set(tokens):
                matches.append((len(tokens), str(term), term))
        return min(matches)[2] if matches else None

    def _worded(
        self, question: ParsedQuestion, text: str, answers: list[str], template: str
    ) -> str:
        """
        The answer as a natural sentence when the writer produces a grounded one.

        A question asked "with a factual approach" keeps the template: it is the
        format the course grades automatically (evaluation 2).
        """
        if self.writer is None:
            return template
        if question.graded:
            logger.info("Answer wording: template (course question format)")
            return template
        wording = self.writer.word(text, answers)
        seconds = "" if wording.seconds is None else f" in {wording.seconds:.2f}s"
        logger.info("Answer wording: %s%s", wording.path, seconds)
        return wording.sentence or template

    def natural(self, graded: bool) -> bool:
        """
        Whether answers are written for a person: labels without QIDs, in sentences.

        The bot does so for every question, with or without the language model (see
        Router), except one in the course's question format (``graded``, see
        question.graded_format), which keeps the graded form with QIDs. The graded
        form is also the default of the handler alone, which most tests use.
        """
        return (self.for_people or self.writer is not None) and not graded

    def answer_comparison(self, comparison: Comparison, graded: bool = False) -> str | None:
        """
        Name the one of two films with the earlier date, higher rating or larger gross.

        Each name is taken as its most plausible candidate that has the value. Many
        films have no rating or box office, and the answer then names them. Otherwise
        a name without the value gives None, so the message can be read as an ordinary
        question instead.
        """
        ordering = comparison.ordering
        keyed, missing = [], []
        for mention in comparison.mentions:
            # Films only, when the name has any: "Star Wars" is also a video game of 1983.
            films = [entity for entity in mention.candidates if self.is_film(entity)]
            values = (
                (self._value_of(entity, ordering), entity) for entity in films or mention.candidates
            )
            found = next(((value, entity) for value, entity in values if value is not None), None)
            if found is not None:
                keyed.append(found)
                continue
            if not films:
                return None
            missing.append(films[0])
        if missing:
            return self._no_value(ordering, missing, self.natural(graded))
        best = (
            max(value for value, _ in keyed)
            if ordering.descending
            else min(value for value, _ in keyed)
        )
        winners = [entity for value, entity in keyed if value == best]
        if not self.natural(graded) or (ordering.predicate, ordering.descending) not in (
            _COMPARISON_SENTENCES
        ):
            return ANSWER_TEMPLATE.format(join_answers(self._render_all(winners)))
        details = ", ".join(
            f"{self._plain(entity)}: {_comparison_value(value, ordering)}"
            for value, entity in keyed
        )
        if len(winners) > 1:
            sentence = f"{join_answers(self._plain_all(winners))} are tied ({details})."
            if comparison.claim:
                # Neither wins, so "not newer" holds and "newer" does not.
                return f"{'Yes' if comparison.negated else 'No'}, {sentence}"
            return sentence
        sentence = _COMPARISON_SENTENCES[ordering.predicate, ordering.descending]
        sentence = f"{sentence.format(winner=self._plain(winners[0]))} ({details})."
        if comparison.claim:
            # The first name was claimed to win: "Is Avatar newer than Titanic?"
            holds = (winners[0] == keyed[0][1]) != comparison.negated
            return f"{'Yes' if holds else 'No'}, {sentence}"
        return sentence

    def answer_yes_no(self, question: YesNoQuestion, graded: bool = False) -> str | None:
        """
        Check whether the graph links the two names, and say how.

        Every pair of candidates is tried in both directions, so a title shared by
        several films still finds the one the question means. A "no" is only given
        when the names fit the relation: a film is not the composer of another film,
        as "Is the pick up in the soundtrack of the godfather?" once read, with "up"
        taken for the film Up. When nothing fits, the result is None and the message
        is read as an ordinary question instead.
        """
        natural = self.natural(graded)
        name = self._plain if natural else self.render
        subject, other = question.subject, question.object
        if other is None:
            return self._has_relation(subject, question.predicates, natural)
        for a in subject.candidates:
            for b in other.candidates:
                links = [
                    (first, predicate, second)
                    for first, second in ((a, b), (b, a))
                    for predicate in (
                        question.predicates or tuple(self.graph.predicates(first, second))
                    )
                    if (first, predicate, second) in self.graph
                ]
                if links:
                    first, predicate, second = min(links, key=_link_rank)
                    return self._yes(predicate, second, first, natural)
        a, b = subject.candidates[0], other.candidates[0]
        if not question.predicates:
            return NO_LINK_TEMPLATE.format(entity=name(a), value=name(b))
        written = {a: subject.text, b: other.text}
        # The name that has the relation is the one the question is about.
        for first, second in ((a, b), (b, a)):
            for predicate in question.predicates:
                actual = self._labelled(self.graph.objects(first, predicate))
                if actual and self._same_kind(second, actual):
                    # "Did Ridley direct Alien?": "Ridley" was linked to Daisy Ridley, but
                    # the user's word is a word of the actual director's name.
                    named = self._answer_named_by(_name_words(written[second]), actual)
                    if named is not None:
                        return self._yes(predicate, named, first, natural)
                    return self._no_with_actual(predicate, second, first, actual, natural)
        if self.is_film(a) and self.is_film(b):
            return None
        if self.is_film(a) or self.is_film(b):
            # Neither ordering has a value: the film has no (labelled) value at all.
            film = a if self.is_film(a) else b
            return HAS_NOT_TEMPLATE.format(
                relation=self._relation_name(question.predicates[0], natural), entity=name(film)
            )
        return NO_TEMPLATE.format(
            value=name(b),
            relation=self._relation_name(question.predicates[0], natural),
            entity=name(a),
        )

    def _has_relation(self, subject, predicates: tuple[URIRef, ...], natural: bool) -> str:
        """ "Has Interstellar won an award?": whether the entity has any value for the relation."""
        name = self._plain if natural else self.render
        names = self._plain_all if natural else self._render_all
        for entity in subject.candidates:
            for predicate in predicates:
                actual = self._labelled(self.graph.objects(entity, predicate))
                if not actual:
                    continue
                if natural:
                    single = self._plain(actual[0]) if len(actual) == 1 else ""
                    listed = join_answers(names(actual))
                    sentence = tail_sentence(predicate, self._shown(entity), listed, single)
                    if sentence:
                        return f"Yes, {sentence}"
                return HAS_TEMPLATE.format(
                    relation=self._relation_name(predicate, natural),
                    entity=name(entity),
                    actual=join_answers(names(actual)),
                )
        return HAS_NOT_TEMPLATE.format(
            relation=self._relation_name(predicates[0], natural),
            entity=name(subject.candidates[0]),
        )

    def _same_kind(self, value: URIRef, actual: list[URIRef | Literal]) -> bool:
        """Whether ``value`` could be one of ``actual``: both films, or both not films."""
        return self.is_film(value) == any(self.is_film(term) for term in actual)

    def _relation_name(self, predicate: URIRef, natural: bool = False) -> str:
        """
        The relation as a sentence names it: the graph's label, or a readable name.

        Answers for a person prefer the readable names ("release date" for "publication
        date"); a predicate without a label in the graph gets one in any case (P569).
        """
        readable = RELATION_NAMES.get(predicate)
        label = self.labels.label(predicate)
        if natural:
            return readable or label or predicate.rsplit("/", 1)[-1]
        return label or readable or predicate.rsplit("/", 1)[-1]

    def _no_value(
        self, ordering: Ordering, terms: list[URIRef | Literal], natural: bool = False
    ) -> str:
        value = _VALUE_NAMES.get(ordering.predicate) or self._relation_name(
            ordering.predicate, natural
        )
        names = self._plain_all(terms) if natural else self._render_all(terms)
        return NO_VALUE_TEMPLATE.format(value=value, names=join_answers(names))

    def _no_answer(self, question: ParsedQuestion) -> str:
        ordering = question.ordering
        if ordering is not None and ordering.numeric and ordering.predicate != question.predicate:
            # The films were found, but none of them has the value to rank them by.
            unranked = self._selected(question)
            if unranked:
                return self._no_value(ordering, unranked, self.natural(question.graded))
        if question.entity is None:
            return NO_SELECTION_TEMPLATE.format(conditions=" and ".join(_conditions(question)))
        entity = self.labels.label(question.entity) or question.mention
        relation = self._relation_name(question.predicate, self.natural(question.graded))
        if question.filters or question.year is not None or question.thresholds:
            # The filters may have removed every answer the graph has.
            unfiltered = len(self._candidates(question))
            if unfiltered:
                return NONE_LEFT_TEMPLATE.format(count=unfiltered, entity=entity, relation=relation)
        if question.target is Target.HEAD:
            return NO_HEAD_ANSWER_TEMPLATE.format(entity=entity, relation=relation)
        return NO_ANSWER_TEMPLATE.format(entity=entity, relation=relation)

    def lookup(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """Graph terms that answer the question: entities or literal values."""
        terms = self._selected(question)
        ordering = question.ordering
        # Ordering by the asked predicate itself only ranks literal values, unless the
        # films were selected by conditions alone: "Which movie released after 2010 came
        # out first?" ranks the films by the release date that selected them.
        if ordering is not None and (
            question.entity is None or ordering.predicate != question.predicate
        ):
            terms = self._best_by(ordering, terms)
        return terms

    def _selected(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """The answers that satisfy the year and the filters, before any ordering."""
        terms = self._candidates(question)
        if question.year is not None:
            terms = self._released(question.year, terms)
        for bound in question.thresholds:
            terms = self._meeting(bound, terms)
        # A name in another sentence may be mentioned for another reason ("I love Brad
        # Pitt. Which movies did Nolan direct?"); one in the same sentence is a condition.
        one_sentence = _SENTENCE_BREAK.search(question.text.strip()) is None
        for condition in question.filters:
            terms = self._apply(condition, terms, people_are_conditions=one_sentence)
        return terms

    def _candidates(self, question: ParsedQuestion) -> list[URIRef | Literal]:
        """
        All answers of the triple pattern, before filters and ordering.

        A question for movies is not answered with a television series or episode the
        person is also credited for, as long as it has at least one film to answer with.
        """
        if question.entity is None:
            # Selected by conditions alone: every work with a value of the predicate, a
            # release date or a rating, is a candidate.
            terms = list(dict.fromkeys(self.graph.subjects(question.predicate, None)))
        else:
            bindings = {"entity": question.entity, "predicate": question.predicate}
            rows = self.graph.query(self._queries[question.target], initBindings=bindings)
            terms = _first_column(rows)
        terms = self._labelled(terms)
        if _wants_films(question):
            films = [term for term in terms if self.is_film(term)]
            if films:
                return films
        return terms

    def _labelled(self, terms) -> list[URIRef | Literal]:
        """
        The terms that can be named: literal values and entities with a label.

        An entity without a label is left out of every answer, as the course asks, so
        that no answer is ever a bare identifier.
        """
        return [
            term
            for term in terms
            if isinstance(term, Literal)
            or (isinstance(term, URIRef) and self.labels.label(term) is not None)
        ]

    def _released(
        self, year: YearCondition, terms: list[URIRef | Literal]
    ) -> list[URIRef | Literal]:
        """
        The answers whose release date satisfies the year condition.

        Answers that have no release date at all (people, literal values) are left
        alone: the year then served to pick the film the question is about.
        """
        dated = [term for term in terms if isinstance(term, URIRef) and self._dates(term)]
        if not dated:
            return terms
        return [
            term for term in dated if any(year.holds(release_year(d)) for d in self._dates(term))
        ]

    def _meeting(
        self, bound: ValueCondition, terms: list[URIRef | Literal]
    ) -> list[URIRef | Literal]:
        """
        The answers with a value of the bound's predicate that meets it.

        An answer without such a value is left out, unlike with a year: a film that has
        no rating is neither above nor below 9.9, and keeping it would list films the
        question does not ask for.
        """
        return [
            term
            for term in terms
            if isinstance(term, URIRef)
            and any(bound.holds(value) for value in self.graph.objects(term, bound.predicate))
        ]

    def _dates(self, term: URIRef) -> list[Literal]:
        return [
            value
            for value in self.graph.objects(term, PUBLICATION_DATE)
            if isinstance(value, Literal)
        ]

    def is_film(self, term: URIRef | Literal) -> bool:
        """Whether the term is an instance of film or of one of its subclasses."""
        return isinstance(term, URIRef) and any(
            kind in self.film_classes for kind in self.graph.objects(term, INSTANCE_OF)
        )

    def _apply(
        self,
        condition: Filter,
        terms: list[URIRef | Literal],
        people_are_conditions: bool = False,
    ) -> list[URIRef | Literal]:
        """
        Keep the answers linked as the filter says, or the others when it is negated.

        A filter that touches none of the answers is ignored: it either comes from a
        name the question mentions for another reason, or it would not change a
        negated answer anyway. A genre is the exception: asked of films, it is a
        condition on them even when none matches ("Which Dario Argento movies are
        comedies?"). So is a person asked of films in the same sentence
        (``people_are_conditions``): "Which movies did Christopher Nolan direct that
        starred Willow Smith?" has no answer, rather than all of her films. A filter on
        a class also accepts its subclasses, so "comedies" keeps the films tagged
        "comedy film" or "romantic comedy".
        """
        candidates = condition.candidates or (None,)
        for candidate in candidates:
            targets = None if candidate is None else self._narrower(candidate)
            linked = {term for term in terms if self._linked(term, condition.predicates, targets)}
            if linked:
                return [term for term in terms if (term in linked) != condition.negated]
        if not condition.negated and (
            self._is_genre_filter(condition, terms)
            or (people_are_conditions and self._is_person_filter(condition, terms))
        ):
            return []
        return terms

    def _is_person_filter(self, condition: Filter, terms: list[URIRef | Literal]) -> bool:
        """Whether the filter names people and the answers are films, none of them a person."""
        if not condition.candidates or not any(self.is_film(term) for term in terms):
            return False
        if any((term, INSTANCE_OF, HUMAN) in self.graph for term in terms):
            return False
        return all(
            (candidate, INSTANCE_OF, HUMAN) in self.graph for candidate in condition.candidates
        )

    def _is_genre_filter(self, condition: Filter, terms: list[URIRef | Literal]) -> bool:
        """
        Whether the filter asks films for a genre: "comedies", "crime movies".

        The answers only need to include films: "Which documentaries did Steven
        Spielberg direct?" does not say "movies", so his series and franchises remain
        among the answers.
        """
        if condition.predicates and GENRE not in condition.predicates:
            return False
        if not any(self.is_film(term) for term in terms):
            return False
        return any(self._is_genre(candidate) for candidate in condition.candidates)

    def _is_genre(self, entity: URIRef) -> bool:
        """Whether films are tagged with the entity, or with the film genre of its name."""
        if entity in self.labels.genres:
            return True
        label = self.labels.label(entity)
        return bool(label) and any(
            genre in self.labels.genres
            for genre in self.labels.entities(normalize(label) + " film")
        )

    def _narrower(self, entity: URIRef) -> frozenset[URIRef]:
        """
        The entity and its subclasses, computed once per entity.

        A genre named without "film" also covers the film genre of that name: questions
        say "dramas", films are tagged "drama film", and the graph does not always place
        the film genre below the general one.
        """
        found = self._subclasses.get(entity)
        if found is None:
            found = subclasses(self.graph, entity)
            label = self.labels.label(entity)
            if label:
                for film_genre in self.labels.entities(normalize(label) + " film"):
                    found |= subclasses(self.graph, film_genre)
            self._subclasses[entity] = found
        return found

    def _linked(
        self,
        term: URIRef | Literal,
        predicates: tuple[URIRef, ...],
        targets: frozenset[URIRef] | None,
    ) -> bool:
        """Whether the term is linked, through one of the predicates, to one of the targets."""
        if not isinstance(term, URIRef):
            return False
        if targets is None:
            return any(
                _exists(self.graph.objects(term, p)) or _exists(self.graph.subjects(p, term))
                for p in predicates
            )
        if not predicates:
            return any(value in targets for value in self.graph.objects(term, None)) or any(
                _exists(self.graph.predicates(target, term)) for target in targets
            )
        return any(
            any(value in targets for value in self.graph.objects(term, p))
            or any((target, p, term) in self.graph for target in targets)
            for p in predicates
        )

    def _best_by(self, ordering: Ordering, terms: list[URIRef | Literal]) -> list[URIRef | Literal]:
        """
        The answers with the smallest or largest value of the ordering predicate.

        Every answer that reaches the best value is kept: most release dates in the
        graph only give the year, so ties are common. Answers without a value to
        order by are all returned, as nothing distinguishes them, unless they are films
        ranked by a rating or box office: none is then the best, and the answer says
        that the value is missing.
        """
        keyed = []
        for term in terms:
            if isinstance(term, URIRef):
                value = self._value_of(term, ordering)
                if value is not None:
                    keyed.append((value, term))
        if not keyed:
            if ordering.numeric and terms and all(self.is_film(term) for term in terms):
                return []
            return terms
        best = max(key for key, _ in keyed) if ordering.descending else min(key for key, _ in keyed)
        return [term for key, term in keyed if key == best]

    def _value_of(self, term: URIRef, ordering: Ordering) -> float | str | None:
        """The term's largest or smallest value of the ordering predicate, if it has one."""
        values = [
            _order_key(value, ordering.numeric)
            for value in self.graph.objects(term, ordering.predicate)
        ]
        values = [value for value in values if value is not None]
        if not values:
            return None
        return max(values) if ordering.descending else min(values)

    def render(self, term: URIRef | Literal) -> str:
        """
        Entities as "Label (QID)", the form the course grades on; literals by their value.

        The answer paths drop unlabelled entities beforehand (see "_labelled"); the
        bare identifier is only a last resort for callers that pass one directly.
        """
        if isinstance(term, Literal):
            return render_literal(term)
        identifier = term.rsplit("/", 1)[-1]
        label = self.labels.label(term)
        return f"{label} ({identifier})" if label else identifier

    def _display_names(self, terms: list[URIRef | Literal]) -> list[str]:
        """Answers as a person reads them: labels without the QID, the best known first."""
        names = [
            display_literal(term) if isinstance(term, Literal) else self.labels.label(term)
            for term in self._by_prominence(terms)
        ]
        return list(dict.fromkeys(name for name in names if name))

    def _by_prominence(self, terms: list[URIRef | Literal]) -> list[URIRef | Literal]:
        """
        The best known first: people with the most acting credits, then entities with
        the most statements about and pointing to them.

        The cast of Forrest Gump starts with Tom Hanks, not with an extra whose name
        comes first in the alphabet. Acting credits come first because cameos and
        archive footage give people many statements of other kinds: counted by
        statements, The Avengers started with Stan Lee and Forrest Gump had John Lennon
        second. Values and ties keep their alphabetical order.
        """

        def key(term: URIRef | Literal) -> tuple[int, int, str]:
            if isinstance(term, Literal):
                return 0, 0, render_literal(term).casefold()
            roles = sum(1 for _ in self.graph.subjects(CAST_MEMBER, term))
            statements = sum(1 for _ in self.graph.predicate_objects(term)) + sum(
                1 for _ in self.graph.subject_predicates(term)
            )
            return -roles, -statements, (self.labels.label(term) or "").casefold()

        return sorted(set(terms), key=key)

    def _plain(self, term: URIRef | Literal) -> str:
        """A name as a person reads it: the label without the QID."""
        if isinstance(term, Literal):
            return display_literal(term)
        return self.labels.label(term) or term.rsplit("/", 1)[-1]

    def _plain_all(self, terms: list[URIRef | Literal]) -> list[str]:
        """
        Answers for a person, the best known first; a long list is cut with a count.

        Up to MAX_LISTED names are given in full; a longer list names the first
        LISTED_BEFORE_COUNT and counts the others ("and 111 others").
        """
        names = list(dict.fromkeys(self._plain(term) for term in self._by_prominence(terms)))
        if len(names) > MAX_LISTED:
            hidden = len(names) - LISTED_BEFORE_COUNT
            names = names[:LISTED_BEFORE_COUNT] + [f"{hidden} others"]
        return names

    def _render_all(self, terms: list[URIRef | Literal]) -> list[str]:
        names = sorted({self.render(term) for term in terms}, key=str.casefold)
        if len(names) > MAX_ANSWERS:
            hidden = len(names) - MAX_ANSWERS
            names = names[:MAX_ANSWERS] + [f"{hidden} more"]
        return names


def _link_rank(link: tuple[URIRef, URIRef, URIRef]) -> int:
    """The rank of a found link among LINK_PREFERENCE; any other link comes last."""
    _, predicate, _ = link
    return (
        LINK_PREFERENCE.index(predicate) if predicate in LINK_PREFERENCE else len(LINK_PREFERENCE)
    )


def _name_words(text: str) -> tuple[str, ...]:
    """The normalized words of a name as the user wrote it, without articles."""
    return tuple(word for word in normalize(text).split() if word not in ("the", "a", "an"))


def _replace_once(text: str, old: str, new: str) -> str:
    """
    Replace the first occurrence of ``old`` in ``text``, ignoring case.

    Quotes around it go too, so that a year added to a title stays outside them
    ("'Drive'" becomes "Drive (2011)", not "'Drive (2011)'").
    """
    found = re.search(rf"[\"'‘“]{re.escape(old)}[\"'’”]", text, re.IGNORECASE) or re.search(
        re.escape(old), text, re.IGNORECASE
    )
    return text if found is None else text[: found.start()] + new + text[found.end() :]


def _comparison_value(value: float | str, ordering: Ordering) -> str:
    """A compared value as the answer shows it: the year of a date, a number as written."""
    if ordering.predicate == PUBLICATION_DATE:
        return str(value)[:4]
    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}"
    return f"{value:g}" if isinstance(value, float) else str(value)


def render_literal(literal: Literal) -> str:
    """Dates as YYYY-MM-DD and whole numbers without a decimal part, as in the course answers."""
    if literal.datatype in (XSD.date, XSD.dateTime):
        return str(literal)[:10]
    if literal.datatype in (XSD.float, XSD.double, XSD.decimal):
        try:
            number = float(str(literal))
        except ValueError:
            return str(literal)
        if number.is_integer():
            return str(int(number))
    return str(literal)


def display_literal(literal: Literal) -> str:
    """
    A value as a person reads it: like render_literal, but a year alone for a year.

    The graph stores a release date known only by its year as January 1: 11,506 of its
    19,543 release dates fall on that day, against about 20 for any other day. Said as
    "1975", such a date is true either way; "January 1, 1975" is wrong for Jaws.
    """
    text = render_literal(literal)
    if literal.datatype in (XSD.date, XSD.dateTime) and text.endswith("-01-01"):
        return text[:4]
    if literal.datatype in (XSD.float, XSD.double, XSD.decimal, XSD.integer) and text.isdigit():
        # Amounts such as a box office are easier to read with separators.
        return f"{int(text):,}" if len(text) > 4 else text
    if literal.datatype is None and _TAG_WORDS.fullmatch(text):
        # User tags join their words with underscores: "alternate_reality".
        return text.replace("_", " ")
    return text


def join_answers(names: list[str]) -> str:
    """Join answers as "A and B" or "A, B, and C", the format of the course examples."""
    if len(names) <= 2:
        return " and ".join(names)
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def _conditions(question: ParsedQuestion) -> list[str]:
    """The year and the bounds of a question, as they read in an answer."""
    phrases = []
    if question.year is not None:
        year = question.year
        phrases.append("released " + _WHEN[year.comparison].format(year.year, year.last))
    for bound in question.thresholds:
        if isinstance(bound.bound, str):
            value = _DATE_BOUNDS[bound.comparison].format(bound.bound)
        else:
            value = _NUMBER_BOUNDS[bound.comparison].format(f"{bound.bound:g}")
        phrases.append(_BOUND_PHRASES[bound.predicate].format(value))
    return phrases


def _wants_films(question: ParsedQuestion) -> bool:
    """Whether the answers, being the subjects of the triples, are meant to be films."""
    return question.asks_for_films and question.target is Target.HEAD


def _order_key(value, numeric: bool) -> float | str | None:
    """Numbers compare as numbers; dates by their day, so a date and a dateTime can tie."""
    if not numeric:
        return render_literal(value) if isinstance(value, Literal) else str(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def _exists(iterator) -> bool:
    return next(iter(iterator), None) is not None


def _first_column(rows: Result) -> list[URIRef | Literal]:
    return [row[0] for row in rows if row[0] is not None]
