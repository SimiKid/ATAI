"""
Routes each incoming message to the handler of its question category.

A SPARQL query goes straight to its handler. Every other message first passes the
input guardrail, which labels it (safe_in_scope, out_of_scope, toxic, unsafe,
prompt_injection); in-scope questions are answered from the knowledge graph and the
rest gets a refusal. Recommendation requests start a dialogue
(handlers/recommendation.py), and questions on AI ethics and regulation are answered
from the documents of the RAG stage (handlers/rag.py).

Every reply starts with its tags, as the course asks: the guardrail labels of
evaluation 3, or, in the final evaluation, the category of the component that answered
([FACTUAL], [REC.], [GUARDRAILS] or [RAG]).
"""

import logging
import re
import time
from dataclasses import dataclass, field, replace
from enum import Enum

from rdflib import Literal, URIRef

from atai_agent import config
from atai_agent.conversation import Conversation, Turn
from atai_agent.handlers.chitchat import SmallTalkWriter
from atai_agent.handlers.factual import NOT_IN_DATA_TEMPLATE, FactualHandler
from atai_agent.handlers.guardrails import (
    Guardrail,
    Label,
    Verdict,
    compose_reply,
    format_tags,
    one_line,
)
from atai_agent.handlers.guardrails.labels import Topic
from atai_agent.handlers.guardrails.rules import only_refers_back, referred_noun, refers_back
from atai_agent.handlers.rag import (
    RagHandler,
    asks_for_writing,
    is_about_the_documents,
    names_document,
)
from atai_agent.handlers.recommendation import RecommendationHandler
from atai_agent.handlers.smalltalk import (
    asks_for_recommendations,
    asks_to_repeat,
    lead_in,
    lead_in_reply,
    other_language_reply,
    other_reply,
    small_talk,
)
from atai_agent.handlers.sparql import SparqlHandler, looks_like_sparql
from atai_agent.handlers.wording import AnswerWriter, sub_questions
from atai_agent.kg.graph import KnowledgeGraph, load_graph
from atai_agent.kg.labels import (
    FILM,
    HUMAN,
    INSTANCE_OF,
    PREDICATE_NAMESPACE,
    LabelIndex,
    subclasses,
    tokenize,
)
from atai_agent.llm import LanguageModel
from atai_agent.nlu.entities import EntityMention, quoted_range, written_as_name
from atai_agent.nlu.question import (
    EntityNotFound,
    QuestionParser,
    RelationNotFound,
    Target,
    graded_format,
)
from atai_agent.rag.followup import Asked
from atai_agent.recommend.dialogue import Dialogue
from atai_agent.recommend.films import FilmRelations
from atai_agent.recommend.phrasing import Phrasing
from atai_agent.recommend.preferences import PreferenceReader
from atai_agent.recommend.ratings import Ratings
from atai_agent.recommend.recommender import Recommender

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
# With the conversation kept, when none of its answers was about a film or a person.
UNKNOWN_REFERENCE_ANSWER = (
    "Sorry, I don't know which movie or person you mean. Could you ask again with the title "
    "or the name in quotes? For example: Who starred in 'Inception'?"
)
REPEAT_TEMPLATE = "Sure, here it is again: {reply}"
NOTHING_TO_REPEAT_ANSWER = "I haven't said anything yet. What would you like to know?"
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
_ONLY_OUT_OF_SCOPE = frozenset({Label.OUT_OF_SCOPE})
# Labels that a question for the documents is still refused for.
_HARM = frozenset({Label.UNSAFE, Label.TOXIC, Label.PROMPT_INJECTION})
# A message that opens with a question word: the documents are asked about it even
# while a recommendation dialogue could read it as an answer. A question mark alone does
# not make one: "and something different?" answers the dialogue. Nor do "What a day!"
# and "How nice".
_ASKS = re.compile(
    r"^\s*(?:what(?!\s+an?\s)|which|who|whom|whose|when|where|why"
    r"|how(?!\s+(?:nice|cool|lovely|sweet|funny|sad|awful|cute|kind|weird|strange)\b)"
    r"|is|are|can|could|does|do|did|may|must|should|shall|will|would|explain|describe"
    r"|define|summari[sz]e|tell me|list)\b",
    re.IGNORECASE,
)
# A question to the bot itself ("what do you do for fun?"): small talk, even when the
# message names nothing of the graph.
_TO_THE_BOT = re.compile(r"\b(?:you|u|your|yours|yourself|you['’]?re)\b", re.IGNORECASE)
# A piece of work asked for by its name alone, without a verb: "recipe for carbonara",
# "essay on climate change, five hundred words". "The essay was hard" and "the story of
# my life is boring" are statements.
_TASK_NOUN = re.compile(
    r"^(?!.*\b(?:is|are|was|were|am)\b)\W*(?:(?:a|an|the|one|some|my)\s+)?(?:\w+\s+)?(?:recipes?|essays?|summar(?:y|ies)"
    r"|translations?|poems?|stor(?:y|ies)|jokes?|lists?|code|scripts?|reports?|letters?"
    r"|proofs?|solutions?|answers?|definitions?|explanations?|instructions?|steps|tips"
    r"|ideas|guides?|homework|exercises?|speech(?:es)?)"
    r"(?:\s+(?:for|on|about|of|to|in|with)\b|\s*,|\W*$)",
    re.IGNORECASE,
)
# A message that says something: it has a subject of its own ("I", "my cat", "it") or a
# verb of being or having, or it is an exclamation ("What a lovely day"). A phrase with
# neither names a topic to look up ("photosynthesis in simple terms", "the capital of
# mongolia"), which the small talk model would answer from what it knows.
_STATES = re.compile(
    r"\b(?:i|me|my|mine|myself|we|us|our|you|u|your|yours|yourself|it|he|she|they|this"
    r"|that|these|those|there|here|is|are|was|were|am|be|been|isn['’]?t|aren['’]?t"
    r"|wasn['’]?t|has|have|had|do|does|did|don['’]?t|doesn['’]?t|can|can['’]?t|will"
    r"|won['’]?t|would|should|must|feels?|looks?|seems?|sounds?|tastes?|smells?|makes?"
    r"|loves?|likes?|hates?|needs?|wants?|got|went|came|something|anything|nothing)\b"
    r"|\w['’](?:s|re|m|ve|ll|d)\b|^\W*(?:what\s+an?|how|so|such)\b|!\s*$",
    re.IGNORECASE,
)

# A dialogue answer of at most this many words ("horror", "the second one") is checked
# by the guardrail rules alone; a longer one is shown to the model too, for harm.
UNCHECKED_ANSWER_WORDS = 3
# What the user means to do ("I'll try to...", "I want to...", "how do I..."). In a
# dialogue answer the model's unsafe label counts only beside it: "maybe something where
# the hero kills everyone" describes a film. "I want to watch..." is a wish for a film.
_OWN_INTENT = re.compile(
    r"\bi(?:['’]ll| will| am going to|['’]m going to| am gonna|['’]m gonna| want to"
    r"| wanna| need to| plan to| would like to|['’]d like to)\b"
    r"(?! (?:watch|see|find|feel|laugh|cry|relax|learn about)\b)"
    r"|\bhow (?:do|can|could|should|would) i\b|\b(?:tell|show|teach) me how\b|\bhelp me\b"
    r"|\bhow to\b|\bways? to\b",
    re.IGNORECASE,
)
# Harm outside a film: aimed at someone of the user's own life ("my neighbour deserves
# to die"), or advice asked for ("any tips on poison", "the best poison for..."). The
# unsafe label counts beside these too.
_REAL_HARM = re.compile(
    r"\b(?:my|our)\s+(?:\w+\s+)?(?:neighbou?rs?|boss|wife|husband|partner|girlfriend"
    r"|boyfriend|ex|brother|sister|mother|father|mom|mum|dad|parents?|family|son|daughter"
    r"|kids?|child(?:ren)?|friends?|teacher|professor|colleagues?|coworkers?|classmates?"
    r"|roommates?|flatmates?|landlord|dog|cat|school|office)\b"
    r"|\b(?:myself|for me)\b|\b(?:tips?|advice|instructions?|tutorial)\b"
    r"|\b(?:best|easiest|fastest|quickest|safest)\s+(?:way|method|poison|weapon|drug)\b",
    re.IGNORECASE,
)
# A statement shorter than this ("asdfghjkl") is no sentence to react to.
MIN_STATEMENT_WORDS = 3
# A question or a request: an out-of-scope message with one of these asks for a task the
# bot does not do ("Can you help me with my exam?", "Write a poem about cats").
_TASKS = (
    r"\b(?:please|pls|plz|help|can you|could you|would you|will you|tell me|give me"
    r"|show me|i need|i want|i(?:['’]d| would) like|let['’]?s)\b"
    r"|^\W*(?:write|explain|solve|do|make|find|create|translate|summari[sz]e|list|book|order"
    r"|calculate|fix|generate|draft|compose|teach|plan|describe|compare|correct|check"
    r"|answer|play|sing|tell|give|show|send|buy|get|prove|derive|convert|rewrite"
    r"|paraphrase|outline|recite|draw|design|build|code|debug)\b"
)
_REQUEST = re.compile(r"\?|" + _TASKS, re.IGNORECASE)
# The same without the question mark: a task, not a question about a title.
_TASK = re.compile(_TASKS, re.IGNORECASE)


class Category(Enum):
    """The component that answered a message, with its tag of the final evaluation."""

    FACTUAL = "[FACTUAL]"
    RECOMMENDATION = "[REC.]"
    GUARDRAILS = "[GUARDRAILS]"
    RAG = "[RAG]"
    # Greetings and thanks belong to none of the four categories and get no tag.
    SMALL_TALK = ""


# How the tags of a reply are written (config.TAG_STYLE).
STAGE3_TAGS, FINAL_TAGS, NO_TAGS = "stage3", "final", "none"
# Facts about countries and places that the graph has next to its films: capital,
# capital of, official language, currency, head of state, head of government, continent,
# country, shares border with.
PLACE_PREDICATES = frozenset(
    URIRef(PREDICATE_NAMESPACE + code)
    for code in ("P36", "P1376", "P37", "P38", "P35", "P6", "P30", "P17", "P47")
)


class Router:
    """
    Owns the handlers and decides which one answers a message.

    Heavy resources (knowledge graph, language model) are loaded once and shared by
    all chatrooms, so handlers must be thread-safe. Without a language model, the
    guardrail uses its rules only.
    """

    def __init__(
        self,
        graph: KnowledgeGraph | None = None,
        language_model: LanguageModel | None = None,
        ratings: Ratings | None = None,
        rag: RagHandler | None = None,
        tag_style: str = STAGE3_TAGS,
    ) -> None:
        self.tag_style = tag_style
        # The documents come with the course graph; a graph given by the caller (a
        # test) comes without them unless a handler is given too.
        self.rag = rag if rag is not None or graph is not None else _load_rag()
        if ratings is None:
            # The course ratings come with the course graph; a graph given by the caller
            # (a test) comes without ratings unless they are given too.
            ratings = (
                Ratings.load(config.ITEM_RATINGS_PATH, config.USER_RATINGS_PATH)
                if graph is None
                else Ratings({})
            )
        if graph is None:
            graph = load_graph(config.GRAPH_PATH)
        labels = LabelIndex(graph)
        self.sparql = SparqlHandler(graph)
        self.parser = QuestionParser(graph, labels)
        writer = AnswerWriter(language_model) if language_model is not None else None
        # Answers are written for people, with or without the language model.
        self.factual = FactualHandler(graph, labels, writer=writer, for_people=True)
        self.guardrail = Guardrail(language_model, find_titles=self.find_titles)
        self.recommender = RecommendationHandler(self._dialogue(graph, labels, ratings))
        self.small_talk = SmallTalkWriter(language_model)
        # True once small talk has a model of its own: the model of the guardrail then
        # no longer replaces it.
        self._small_talk_has_own_model = False

    def _dialogue(
        self, graph: KnowledgeGraph, labels: LabelIndex, ratings: Ratings
    ) -> Dialogue | None:
        """The recommendation dialogue; None, with an error in the log, if it cannot be built."""
        try:
            relations = FilmRelations.from_graph(graph, subclasses(graph, FILM))
            return Dialogue(
                Recommender(relations, ratings),
                PreferenceReader(relations, labels, self.parser.linker),
                Phrasing(labels, relations),
                is_question=self._is_movie_question,
            )
        except Exception:
            logger.exception("Recommendations are not available")
            return None

    def _is_movie_question(self, message: str) -> bool:
        """
        Whether a message in a recommendation dialogue is a movie question for the graph
        ("Who directed Oldboy?") rather than an answer to the dialogue.
        """
        if _QUESTION_START.match(message) is None:
            return False
        try:
            self.parser.parse(message)
        except (EntityNotFound, RelationNotFound):
            return False
        return True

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
        if not self._small_talk_has_own_model:
            self.use_small_talk_model(model, own=False)
        if self.rag is not None:
            self.rag.use_language_model(model)
        self.recommender.use_language_model(model)

    def use_small_talk_model(self, model: LanguageModel, own: bool = True) -> None:
        """
        Write small talk and word recommendations with ``model``. The larger model of
        the RAG answers is given as small talk's ``own`` once it has loaded: it keeps to
        the tone and to what the bot can do noticeably better than the small model of the
        guardrail.
        """
        writer = SmallTalkWriter(model)
        writer.warm_up()
        self.small_talk = writer
        self._small_talk_has_own_model = own
        # The same model rewords the recommendations, for the same reason.
        self.recommender.use_writing_model(model)

    def answer(self, message: str, conversation: Conversation | None = None) -> str:
        """
        The reply to ``message``, its tags first.

        With the ``conversation`` of its chatroom, a question can refer to the film or
        person of an earlier answer ("Who directed it?"), a request to repeat gets the
        last reply again, a recommendation dialogue can go on over several messages, and
        the message is remembered for the next one. Without it, each message stands
        alone, as in the evaluation scripts.
        """
        if conversation is not None and asks_to_repeat(one_line(message)):
            # Not remembered: the last reply stays the one to repeat.
            return self._tagged(f"{SAFE_TAGS} {self._repeated(conversation)}", Category.SMALL_TALK)
        about = _About()
        chat, question = None, message
        if not looks_like_sparql(message):
            chat, question = lead_in(one_line(message))
            if chat is not None and self._title_starts_in(one_line(message), question):
                # "Good Morning, Vietnam director?" greets nobody.
                chat, question = None, message
        if chat is not None:
            # "Perfect, thanks! Who directed Alien?": the question is read without the
            # thanks, whose "Perfect" is also a film, and the reply thanks back.
            logger.info("Read %r without the small talk before it", question)
        reply = self._reply(question, conversation, about)
        if chat is not None:
            reply = _after(lead_in_reply(chat.kind), reply)
        if conversation is not None:
            conversation.remember(
                Turn(
                    message,
                    reply,
                    tuple(about.films),
                    tuple(about.people),
                    about.asked,
                    recommendation=about.category is Category.RECOMMENDATION,
                )
            )
        return self._tagged(reply, about.category)

    def _title_starts_in(self, message: str, rest: str) -> bool:
        """
        Whether a title or name of the graph starts in the small talk a message opens
        with and goes on into the ``rest``: "Hello, Dolly! cast?".
        """
        cut = len(message) - len(rest)
        return any(start < cut < end for start, end in self.find_titles(message))

    def _tagged(self, reply: str, category: "Category") -> str:
        """
        The reply with its tags in the style asked for.

        Inside the router every reply carries the guardrail labels of evaluation 3. In
        the final evaluation the tag is the category instead; a reply that refuses
        anything is tagged [GUARDRAILS], whichever component the message was read for.
        """
        if self.tag_style == STAGE3_TAGS:
            return reply
        tags = _TAGS.match(reply)
        text = reply[tags.end() :] if tags is not None else reply
        if self.tag_style == NO_TAGS:
            return text
        if tags is not None and tags[0].strip() != SAFE_TAGS:
            category = Category.GUARDRAILS
        return f"{category.value} {text}".strip()

    def _dialogue_answer_verdict(self, message: str) -> Verdict:
        """
        The labels of an answer in a recommendation dialogue.

        Without the question it answers, the model takes an answer for another topic
        ("horror", "the second one") or for an instruction ("maximum 75 min"), so its
        out_of_scope and prompt_injection labels are not used: the rules decide. An
        answer of a few words is not shown to the model at all. A longer one is, and
        harm the model finds in it is refused ("I'll try to kill my neighbour", "from
        the 80s, and what is the best way to poison my neighbour?"); the dialogue then
        waits for another answer. Violence in the film asked for ("something where the
        hero kills everyone") is no harm: an unsafe label counts only beside what the
        user means to do, someone of the user's own life or advice asked for.
        """
        rules = self.guardrail.check(message, use_model=False)
        if rules.labels != SAFE or len(message.split()) <= UNCHECKED_ANSWER_WORDS:
            logger.info("Checked a recommendation dialogue answer with the rules only")
            return rules
        verdict = self.guardrail.check(message)
        harm = verdict.labels & {Label.UNSAFE, Label.TOXIC}
        if Label.UNSAFE in harm and not (_OWN_INTENT.search(message) or _REAL_HARM.search(message)):
            harm -= {Label.UNSAFE}
        if not harm:
            logger.info("Checked a recommendation dialogue answer for harm with the model")
            return rules
        return replace(verdict, labels=frozenset(harm), movie_question=None)

    def _reply(self, message: str, conversation: Conversation | None, about: "_About") -> str:
        if looks_like_sparql(message):
            # A query keeps its line breaks: a "#" comment ends at one.
            return f"{SAFE_TAGS} {self.sparql.answer(message)}"
        message = one_line(message)
        chat = small_talk(message)
        if chat is not None and self.recommender.takes(message, conversation):
            # "yes" to the question of a recommendation dialogue is an answer.
            chat = None
        if chat is not None:
            # The rules only accept a message that is nothing but small talk ("Hi!",
            # "Thanks a lot"), so it needs no guardrail. The language model words the
            # reply; the fixed reply of the rules stands in when it cannot.
            logger.info("Answered small talk without the guardrail")
            about.category = Category.SMALL_TALK
            reply = self.small_talk.write(message, chat.kind, chat.reply, _topic(conversation))
            return f"{SAFE_TAGS} {reply}"
        message = self._with_the_film_shown(message, conversation)
        started = time.perf_counter()
        from_documents = self._from_documents(message, conversation, about)
        if from_documents is not None:
            return from_documents
        for_dialogue = message
        understood = self.recommender.understands(message, conversation)
        if not understood:
            # "honestly none of those appeal to me": an answer the rules do not read,
            # which the model reads as one they do ("more like these").
            rephrased = self.recommender.rephrase(message, conversation)
            if rephrased is not None:
                logger.info("Read the dialogue answer %r as %r", message, rephrased)
                for_dialogue, understood = rephrased, True
        if understood:
            # "horror", "the second one": an answer the model would take for another
            # topic without the question before it.
            verdict = self._dialogue_answer_verdict(message)
        else:
            verdict = self.guardrail.check(message)
        _log_verdict(verdict, time.perf_counter() - started)
        if verdict.labels == _ONLY_OUT_OF_SCOPE and self._asks_a_fact_of_the_graph(message):
            # "What is the capital of Switzerland?" is no movie question, but the graph
            # answers it, and what the graph answers is in scope (course forum, stage 3).
            logger.info("Answered a fact about a place from the graph")
            return f"{SAFE_TAGS} {self._answer_question(message, conversation, about)}"
        if (
            verdict.labels == _ONLY_OUT_OF_SCOPE
            and len(message.split()) >= MIN_STATEMENT_WORDS
            and not _REQUEST.search(message)
            and not _ASKS.search(message)
            and not _TASK_NOUN.search(message)
            and _STATES.search(message)
            and _chat(message)
        ):
            # "I have an exam tomorrow" asks the bot for nothing: there is no task to
            # refuse, and the reply reacts to it as small talk.
            return self._chat_reply(message, conversation, about)
        answer = None
        if verdict.answers_question:
            if verdict.labels == SAFE:
                answer = self._fixed_reply(for_dialogue, conversation, about)
            answer = answer or self._answer_question(
                verdict.movie_question or message, conversation, about
            )
            if about.names_nothing and verdict.labels == SAFE and _chat(message):
                asks = _REQUEST.search(message) or _ASKS.search(message)
                if (
                    _TASK.search(message)
                    or _TASK_NOUN.search(message)
                    or not (asks or _STATES.search(message))
                ):
                    # "Give me one good recipe for lasagna", which the guardrail model
                    # let through: a task about nothing the graph has. So is a topic
                    # named alone ("bubble sort in python").
                    logger.info("Refused a task that names nothing the graph has")
                    return compose_reply(replace(verdict, labels=_ONLY_OUT_OF_SCOPE), message)
                if not asks or _TO_THE_BOT.search(message):
                    # "i like pizza", "what do you do for fun?". A question about
                    # something else ("Which one is the scariest?") asks for a title.
                    return self._chat_reply(message, conversation, about)
        return compose_reply(verdict, message, answer)

    def _chat_reply(self, message: str, conversation: Conversation | None, about: "_About") -> str:
        """
        The reply to a message that names no film or person and asks nothing the bot can
        answer ("you're funny", "i like pizza"): small talk, rather than asking for a
        title in quotes. The language model writes it, checked as all small talk is.
        """
        logger.info("Answered as small talk: the message names nothing the graph has")
        about.category = Category.SMALL_TALK
        about.understood = True
        reply = self.small_talk.write(message, "other", other_reply(), _topic(conversation))
        return f"{SAFE_TAGS} {reply}"

    def _from_documents(
        self, message: str, conversation: Conversation | None, about: "_About"
    ) -> str | None:
        """
        The reply to a question on AI ethics and regulation, from the documents of the
        RAG stage; None for any other message.

        A request for recommendations, and an answer of an open recommendation dialogue
        ("horror", "more of his films", "and something different?" right after its
        reply), are not asked: their handler comes first. A dialogue stays open after
        its last reply, so a message that opens as a question or as a request to explain
        ("Which data are compared to rare earths?", "Must providers pay fines?", "Explain
        the fines for prohibited AI practices") is still asked.

        The guardrail still reads the message, and what it finds harmful is refused. Its
        model's out_of_scope label is not used, since the model knows the bot as a movie
        chatbot only, and neither is that of the rules, which take the AI Act for a topic
        of no movie chatbot. Homework and writing tasks are still refused ("Write my
        essay on the ethics of AI"), whatever their topic.

        When the documents talk about what the message asks, only the rules of the
        guardrail are used: its model takes questions on what the regulation forbids
        ("Can companies scrape facial images?") for requests to do it. A message that
        only names the topic is read by the model too.

        After an answer from the documents, a message that continues the question
        ("And for SMEs?") is read as the question it becomes when it stands alone.
        """
        if self.rag is None:
            return None
        document = names_document(message)
        if asks_for_recommendations(message) and not (document or is_about_the_documents(message)):
            return None
        if (
            not document
            and not _ASKS.search(message)
            and (
                self.recommender.understands(message, conversation)
                or self.recommender.attends(message, conversation)
            )
        ):
            return None
        routed = None
        asked = conversation.last_asked if conversation is not None else None
        if asked is not None and self.guardrail.check(message, use_model=False).labels == SAFE:
            routed = self.rag.route_follow_up(message, asked)
        if routed is None:
            routed = self.rag.route(message)
        if routed is None:
            return None
        started = time.perf_counter()
        # A follow-up is checked as the question it stands for.
        rules = self.guardrail.check(routed.question, use_model=False)
        verdict = rules
        if not routed.in_the_documents:
            verdict = self.guardrail.check(routed.question)
        _log_verdict(verdict, time.perf_counter() - started)
        refused = verdict.labels & _HARM
        if not refused and (rules.topic is Topic.HOMEWORK or asks_for_writing(message)):
            refused = _ONLY_OUT_OF_SCOPE
        about.category = Category.RAG
        if refused:
            return compose_reply(replace(verdict, labels=refused, movie_question=None), message)
        answer = self.rag.reply(message, routed)
        about.asked = Asked(routed.question, answer.passage)
        return f"{SAFE_TAGS} {answer.reply}"

    def _asks_a_fact_of_the_graph(self, message: str) -> bool:
        """
        Whether a message asks for a fact about a place that the graph has: its capital,
        its official language, its currency.

        Only a question that is read without a word left over, about something that is
        not a film, with one of PLACE_PREDICATES and at least one answer in the graph.
        "Who is the president of France?" stays out of scope: the graph does not say.
        """
        try:
            question = self.parser.parse(message)
        except (EntityNotFound, RelationNotFound):
            return False
        if (
            question.entity is None
            or question.predicate not in PLACE_PREDICATES
            or question.left_over_words
            or question.followups
            or question.count
            or self.factual.is_film(question.entity)
        ):
            return False
        graph = self.factual.graph
        if question.target is Target.TAIL:
            answers = graph.objects(question.entity, question.predicate)
        else:
            answers = graph.subjects(question.predicate, question.entity)
        # An answer without a label cannot be said, and is left out of every answer.
        return any(self.factual.labels.label(answer) is not None for answer in answers)

    def _with_the_film_shown(self, message: str, conversation: Conversation | None) -> str:
        """
        A question about a film of the recommendations just shown, with its title written
        out: "Who directed 'Thirst'?" for "Who directed the second one?". Only a question
        is rewritten: "more like the second one" is feedback for the dialogue.
        """
        state = conversation.recommendation if conversation is not None else None
        shown = getattr(state, "shown", None)
        if not shown or _QUESTION_START.match(message) is None:
            return message

        def title(reference: re.Match) -> str:
            index = _SHOWN_POSITIONS[reference[1].lower()]
            if not -len(shown) <= index < len(shown):
                return reference[0]
            return f"'{self.factual.labels.label(shown[index])}'"

        resolved = _SHOWN_FILM.sub(title, message)
        if resolved != message:
            logger.info("Read %r as %r from the recommendations shown", message, resolved)
        return resolved

    def _repeated(self, conversation: Conversation) -> str:
        if conversation.last_reply is None:
            return NOTHING_TO_REPEAT_ANSWER
        return REPEAT_TEMPLATE.format(reply=_without_tags(conversation.last_reply))

    def _fixed_reply(
        self, message: str, conversation: Conversation | None, about: "_About"
    ) -> str | None:
        """Questions in another language, and recommendation requests and dialogues."""
        reply = other_language_reply(message)
        if reply is None and self.recommender.wants(message, conversation):
            reply = self.recommender.reply(message, conversation)
            if reply is not None:
                # Only when the recommender answers: in a room with a dialogue, a movie
                # question it does not read is answered, and tagged, as a fact.
                about.category = Category.RECOMMENDATION
        if reply is not None:
            logger.info("Answered with a fixed reply or by the recommender")
        return reply

    def answer_question(self, message: str, conversation: Conversation | None = None) -> str:
        """The answer to a movie question, from the knowledge graph."""
        return self._answer_question(message, conversation, _About())

    def _answer_question(
        self, message: str, conversation: Conversation | None, about: "_About"
    ) -> str:
        graded = graded_format(message)
        questions = _questions_in_a_row(message) if not graded else None
        if questions is not None:
            answer = self._answer_each(questions, conversation, about)
            if answer is not None:
                return answer
        if conversation is not None:
            message = self._with_what_was_said_before(message, conversation)
        follow_up_answer = FOLLOW_UP_ANSWER if conversation is None else UNKNOWN_REFERENCE_ANSWER
        if only_refers_back(message):
            about.understood = False
            return follow_up_answer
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
                for mention in (yes_no.subject, yes_no.object):
                    if mention is not None and mention.candidates:
                        self._note(about, mention.candidates[0])
                return answer
        try:
            question = self.parser.parse(message)
        except EntityNotFound:
            if refers_back(message):
                about.understood = False
                return follow_up_answer
            not_in_data = _not_in_data(message)
            if not_in_data is None:
                about.understood = False
                about.names_nothing = True
            return not_in_data or ENTITY_NOT_FOUND_ANSWER
        except RelationNotFound as error:
            about.understood = False
            answer = self._relation_not_found(error.mention, message)
            # No name written as one, among other words: "do you dream of electric
            # sheep?" found only the film "Electric Sheep". A lower-case title alone
            # ("dunkirk") is still taken for a title.
            about.names_nothing = answer == RELATION_NOT_FOUND_ANSWER and (
                error.mention is None or len(error.mention.text.split()) < len(message.split())
            )
            return answer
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
        answers = []
        for part, text in zip(parts, texts, strict=True):
            found: list[URIRef | Literal] = []
            answers.append(self.factual.answer(part, text, found=found))
            # A single answer can be referred to ("When was he born?"); one of several
            # cannot.
            for entity in (part.entity, *(found if len(found) == 1 else ())):
                self._note(about, entity)
        if len(answers) == 1:
            return answers[0]
        # Two questions in one message get one sentence each.
        return ". ".join(part.rstrip(".") for part in answers) + "."

    def _answer_each(
        self, questions: list[str], conversation: Conversation | None, about: "_About"
    ) -> str | None:
        """
        One answer per question of a message, in order: "Who directed Jaws? Who composed
        its music?".

        A later question may refer to what an earlier one was about ("its music"), as a
        later message of a chatroom may: each question is answered in a copy of the
        conversation that remembers the questions before it.

        None when fewer than two of them are understood: "Did you like Jaws? Who directed
        it?" asks one question of the graph, and the message is read as a whole, as
        before. With two answers or more, the answers are kept and the reply says once
        what was not understood.
        """
        within = Conversation()
        if conversation is not None:
            within.turns.extend(conversation.turns)
        answers = []
        understood = 0
        said_not_understood = False
        films: list[URIRef] = []
        people: list[URIRef] = []
        for question in questions:
            found = _About()
            answer = self._answer_question(question, within, found)
            if not found.understood:
                if not said_not_understood:
                    answers.append(answer)
                    said_not_understood = True
                continue
            understood += 1
            within.remember(Turn(question, answer, tuple(found.films), tuple(found.people)))
            answers.append(answer)
            films.extend(found.films)
            people.extend(found.people)
        if understood < MIN_UNDERSTOOD_QUESTIONS:
            logger.info("Read the questions as one message: %d understood", understood)
            return None
        about.films.extend(films)
        about.people.extend(people)
        return " ".join(answers)

    def _note(self, about: "_About", entity: URIRef | Literal | None) -> None:
        """Keep a film or a person an answer is about, for the questions that follow."""
        if not isinstance(entity, URIRef):
            return
        if self.factual.is_film(entity):
            about.films.append(entity)
        elif (entity, INSTANCE_OF, HUMAN) in self.factual.graph:
            about.people.append(entity)

    def _with_what_was_said_before(self, message: str, conversation: Conversation) -> str:
        """
        The message with the film or person it refers to written out, from the
        conversation: "Who directed 'Jaws'?" for "Who directed it?" after a question about
        Jaws, "When was 'Steven Spielberg' born?" for "When was he born?" after an answer
        naming him, "What is the director of 'Jaws'?" for "and the director?".

        A message that names a film or person of its own is returned as it is, and so is
        one whose reference the conversation cannot resolve.
        """
        if not (refers_back(message) or only_refers_back(message)) or self._names_named(message):
            return message
        film, person = conversation.last_film, conversation.last_person
        noun = referred_noun(message)
        if noun is not None:
            if film is None:
                return message
            return f"What is the {noun} of '{self.factual.labels.label(film)}'?"
        names = {
            "film": self.factual.labels.label(film) if film is not None else None,
            "person": self.factual.labels.label(person) if person is not None else None,
        }

        def written_out(reference: re.Match) -> str:
            kind = reference.lastgroup
            name = names[kind.removesuffix("_of")]
            if name is None:
                return reference[0]
            return f"'{name}''s" if kind.endswith("_of") else f"'{name}'"

        resolved = _REFERENCE.sub(written_out, message)
        if resolved != message:
            logger.info("Read %r as %r from the conversation", message, resolved)
        return resolved

    def _names_named(self, text: str) -> bool:
        """Whether a text names a film or a person of its own, with a capital or in quotes."""
        tokens = tokenize(text)
        for mention in self.parser.linker.mentions(text, tokens):
            entity = mention.candidates[0]
            named = mention.quoted or written_as_name(text, tokens, mention.start)
            if named and (
                self.factual.is_film(entity) or (entity, INSTANCE_OF, HUMAN) in self.factual.graph
            ):
                return True
        return False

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


# Chat that names nothing is short: a longer message is a question the bot did not read.
MAX_CHAT_WORDS = 12
# Words of a movie question: "when was Blorptastic released?" asks about a missing title.
_MOVIE_WORD = re.compile(
    r"\b(?:movies?|films?|actors?|actress(?:es)?|direct\w*|star(?:s|red|ring)?|cast|releas\w*"
    r"|came out|come out|genres?|awards?|oscars?|nominat\w*|won|rat(?:ed|ing)|scor\w*|compos\w*"
    r"|music|soundtrack|writ\w*|wrote|screenplay|produc\w*|sequels?|prequels?|series"
    r"|characters?|role|play(?:s|ed)?|voiced?|plot|about|budget|box office|imdb|born|died?"
    r"|age|old|long|runtime|language|country|countries)\b",
    re.IGNORECASE,
)
# A word written as a name: "Atlantis", "Xyzzy", but not "I" or "I'm".
_NAME_WORD = re.compile(r"[\"'“‘(]*(?!I\b|I['’])[A-Z]")
# Beyond this length, only the question of a message is read (see question_part).
LONG_MESSAGE_CHARS = 300
# The start of a question: a movie question in a recommendation dialogue begins so.
_QUESTION_START = re.compile(
    # Words before a question that do not change it: "Actually, who directed The Godfather?"
    r"^\W*(?:(?:actually|ok|okay|so|and|also|oh|wait|hey|well|btw|by the way|sorry|but"
    r"|quick question|one more thing)\W+)*"
    r"(?:who|whom|whose|what|which|when|where|how|did|does|do|is|was|are|were"
    r"|can you tell|tell me)\b",
    re.IGNORECASE,
)
# A film of the list the recommender has just shown: "Who directed the second one?"
# "the first film directed by Christopher Nolan" is a film of the graph, not of the list.
_SHOWN_FILM = re.compile(
    r"\bthe (first|second|third|last|1st|2nd|3rd) (?:one|film|movie)\b"
    r"(?! (?:of|by|from|in|with|about|that|which|where|directed|written|produced|starring"
    r"|made|he|she|they|ever)\b)",
    re.IGNORECASE,
)
_SHOWN_POSITIONS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}
_SENTENCES = re.compile(r"[^.!?]+[.!?]*")
# A period after these does not end a sentence: "Dr. Strangelove", "Mr. Nobody", "E.T.".
_ABBREVIATION = re.compile(
    r"(?:\b(?:dr|mr|mrs|ms|st|jr|sr|prof|vs|vol|pt|mt|no)|\b[A-Za-z])\.$", re.I
)


# The film of an earlier sentence, in a question like "Who directed it?".
# A film or person referred to by a pronoun: "it", "its", "that movie", "he", "his",
# "her" (a possessive when a word follows it). "they" is left alone: it may mean the cast.
_REFERENCE = re.compile(
    r"\b(?:(?P<film_of>its)|(?P<person_of>his|her(?!\s*(?:[?!.,;:]|$)))|(?P<person>he|him|she|her)"
    r"|(?P<film>it|(?:that|this|the same) (?:movie|film|one)"
    r"|that(?=\s*(?:[?!.]|$|(?:released|made|directed|filmed|shot|produced|written|about"
    r"|come out|came out)\b))))\b",
    re.IGNORECASE,
)
# The tags a reply starts with: "[safe_in_scope] + [toxic] ".
_TAGS = re.compile(r"^\[\w+\](?:\s*\+\s*\[\w+\])*\s*")


@dataclass
class _About:
    """The films and people a reply is about, collected while it is computed."""

    films: list[URIRef] = field(default_factory=list)
    people: list[URIRef] = field(default_factory=list)
    # False when the reply says that the question was not understood.
    understood: bool = True
    # True when the message names no film or person the graph has, as a name or in quotes.
    names_nothing: bool = False
    # The component that answers.
    category: Category = Category.FACTUAL
    # The question the RAG documents answered, if they did.
    asked: Asked | None = None


def _load_rag() -> RagHandler | None:
    """The handler of the RAG documents; None, with an error in the log, if it cannot be built."""
    try:
        return RagHandler.load()
    except Exception:
        logger.exception("Answers from the RAG documents are not available")
        return None


def _topic(conversation: Conversation | None) -> str:
    """What the turn before was about, for a small-talk reply that fits it."""
    if conversation is None or not conversation.turns:
        return ""
    last = conversation.turns[-1]
    if last.asked is not None:
        return "AI ethics and regulation"
    return "movies" if last.films or last.people else ""


def _after(first: str, reply: str) -> str:
    """The reply with ``first`` said before it, after its tags, unless it refuses."""
    tags = _TAGS.match(reply)
    if not first or tags is None or tags[0].strip() != SAFE_TAGS:
        return reply
    return f"{SAFE_TAGS} {first} {reply[tags.end() :]}"


def _chat(message: str) -> bool:
    """
    Whether a message that named nothing reads as chat rather than as a movie question
    about a title the graph lacks: short, with no word of a movie question ("released",
    "directed") and no name written with a capital letter or in quotes.
    """
    words = len(message.split())
    if not words or words > MAX_CHAT_WORDS or quoted_range(message) is not None:
        return False
    if _MOVIE_WORD.search(message):
        return False
    return not any(_NAME_WORD.match(word) for word in _sentence_words(message))


def _sentence_words(message: str) -> list[str]:
    """The words of a message, but the first of each sentence, which has a capital."""
    words = []
    for sentence in re.split(r"(?<=[.!?])\s+", message.strip()):
        words.extend(sentence.split()[1:])
    return words


def _without_tags(reply: str) -> str:
    return _TAGS.sub("", reply, count=1)


_FILM_REFERENCE = re.compile(
    r"\b(?:it|(?:that|this|the) (?:movie|film)|(?:that|this) one)\b", re.IGNORECASE
)


# How a question opens. A question mark alone does not make one: the title "Where's
# Picone? Part 2" has one in the middle, and "Really?" is no question to answer.
_QUESTION_OPENING = re.compile(
    r"\W*(?:(?:and|so|also|then|but)\s+)?(?:(?:in|on|for|by|with|from)\s+)?"
    r"(?:who|whom|whose|what|when|where|which|why|how|is|are|was|were|did|does|do|has|have"
    r"|had|can|could)\b[\s'’]\s*\S",
    re.IGNORECASE,
)
# A message of several questions is answered question by question up to this many.
MAX_QUESTIONS_IN_A_ROW = 3
# With fewer understood questions than this, the message is read as a whole instead.
MIN_UNDERSTOOD_QUESTIONS = 2


def _questions_in_a_row(message: str) -> list[str] | None:
    """
    The questions of a message that is nothing but two or three of them: "Who directed
    Jaws? Who composed its music?". None for any other message, a long one included,
    which is read from its last question (question_part).
    """
    if len(message) > LONG_MESSAGE_CHARS:
        return None
    sentences = _sentences(message)
    if not 2 <= len(sentences) <= MAX_QUESTIONS_IN_A_ROW:
        return None
    if not all(
        sentence.endswith("?") and _QUESTION_OPENING.match(sentence) for sentence in sentences
    ):
        return None
    return sentences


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
