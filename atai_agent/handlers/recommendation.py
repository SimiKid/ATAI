"""
Movie recommendations, the topic of evaluation 4: where requests and their dialogue arrive.

A request ("I enjoyed The Handmaiden and Decision to Leave. What else do you
recommend?") starts a dialogue (atai_agent/recommend/dialogue.py), whose state is kept
in the conversation of the chatroom. Other questions may come in between: the dialogue
then waits, and only a message that clearly takes it up again goes back to it.
"""

import copy
import logging
import re

from atai_agent import config
from atai_agent.conversation import Conversation
from atai_agent.handlers.smalltalk import asks_for_recommendations, recommendation_reply
from atai_agent.llm import LanguageModel
from atai_agent.recommend.acts import DialogueActReader
from atai_agent.recommend.dialogue import Dialogue, Reply
from atai_agent.recommend.wording import RecommendationWriter

logger = logging.getLogger(__name__)

# An answer in a dialogue is at most a sentence or two: "horror", "the second one", "I do
# not mind, but I want something short, maximum 75 min, because I don't have all
# evening". Longer messages go through the whole guardrail.
MAX_ANSWER_WORDS = 30
# A message right after a reply of the dialogue is taken for an answer to it, by its form
# alone, when it has at most this many words (attends).
SHORT_ANSWER_WORDS = 12
# A message that opens with a question word is a question, not an answer to the dialogue.
_OPENS_A_QUESTION = re.compile(
    r"^\W*(?:(?:ok|okay|so|and|but|oh|wait|well)\W+)*(?:who|whom|whose|what|which|when"
    r"|where|why|how|is|are|was|were|did|does|do|can|could|tell me)\b",
    re.IGNORECASE,
)


class RecommendationHandler:
    """
    Answers recommendation requests and the dialogue that follows them.

    The router calls ``reply`` for every safe message that asks for recommendations and,
    while a dialogue goes on (``conversation.recommendation`` is set), for every later
    safe message of the room. ``reply`` returns None for a message that is not part of
    the dialogue, which is then answered as a movie question.

    ``conversation`` is None when the caller keeps no conversation, as the evaluation
    scripts do: a request is then answered with recommendations at once. Without a
    ``dialogue`` (the recommender could not be built), a request gets a fixed reply.
    """

    def __init__(self, dialogue: Dialogue | None = None) -> None:
        self.dialogue = dialogue
        # Reads the answers the rules of the dialogue do not understand; None without a
        # language model.
        self.acts: DialogueActReader | None = None
        # Rewords the recommendations; without a model, the dialogue's sentences stay.
        self.writer = RecommendationWriter()

    def use_language_model(self, model: LanguageModel) -> None:
        reader = DialogueActReader(model)
        reader.warm_up()
        self.acts = reader

    def use_writing_model(self, model: LanguageModel) -> None:
        """Reword the recommendations with ``model``, unless the setting turns it off."""
        if not config.LLM_RECOMMENDATION_WORDING:
            return
        writer = RecommendationWriter(model)
        writer.warm_up()
        self.writer = writer

    def wants(self, message: str, conversation: Conversation | None) -> bool:
        """Whether ``message`` is for the recommender: a request, or a dialogue goes on."""
        in_dialogue = conversation is not None and conversation.recommendation is not None
        return in_dialogue or asks_for_recommendations(message)

    def understands(self, message: str, conversation: Conversation | None) -> bool:
        """
        Whether a message is an answer of the dialogue in progress, whose topic the
        guardrail model cannot judge without the question before it (Router).
        """
        if self.dialogue is None or conversation is None or conversation.recommendation is None:
            return False
        if len(message.split()) > MAX_ANSWER_WORDS:
            return False
        return self.dialogue.understands(
            message, conversation.recommendation, _attending(conversation)
        )

    def rephrase(self, message: str, conversation: Conversation | None) -> str | None:
        """
        What an answer the rules do not understand stands for, read by the language
        model ("honestly none of those appeal to me" stands for "more like these"); the
        message itself when the dialogue's rules read it after all; None when it is not
        an answer to the dialogue or no model reads it.

        Only a message right after a reply of the dialogue is read, no longer than an
        answer and not opening with a question word: a question goes to the graph or the
        documents. The dialogue first tries the message on a copy of its state, since it
        reads more than ``understands`` tells ("so go ahad recommend").
        """
        if self.acts is None or not self.attends(message, conversation):
            return None
        trial = self.dialogue.answer(message, copy.deepcopy(conversation.recommendation))
        if trial is not None and trial.understood:
            return message
        return self.acts.read(message, conversation.last_reply or "")

    def attends(self, message: str, conversation: Conversation | None) -> bool:
        """
        Whether a message answers the reply the dialogue just gave, as far as its form
        tells: it comes right after it, is no longer than an answer and does not open
        with a question word ("and something different?", "none of those appeal to me").
        """
        if self.dialogue is None or conversation is None or conversation.recommendation is None:
            return False
        if not _attending(conversation) or len(message.split()) > SHORT_ANSWER_WORDS:
            return False
        return _OPENS_A_QUESTION.match(message) is None

    def _starts_over(self, message: str, state) -> bool:
        """
        Whether a request in a dialogue in progress asks for something new: it names
        films, a genre or a person ("now can you recommend me a horror movie?"). What the
        dialogue had settled before is then forgotten. "Can you recommend some from the
        80s?" goes on with the dialogue.
        """
        preferences = self.dialogue.reader.read(message)
        return bool(preferences.liked or preferences.wanted)

    def takes(self, message: str, conversation: Conversation | None) -> bool:
        """
        Whether a message that also reads as small talk ("yes", "ok", "no thanks") answers
        the dialogue in progress, and is therefore not small talk (Router).
        """
        if self.dialogue is None or conversation is None or conversation.recommendation is None:
            return False
        return self.dialogue.takes(message, conversation.recommendation, _attending(conversation))

    def reply(self, message: str, conversation: Conversation | None) -> str | None:
        if self.dialogue is None:
            return recommendation_reply(message)
        if conversation is None:
            if not asks_for_recommendations(message):
                return None
            return self.dialogue.recommend_at_once(message) or recommendation_reply(message)
        state = conversation.recommendation
        shown_before = list(state.shown) if state is not None else []
        asks = asks_for_recommendations(message)
        if asks and state is not None and self.dialogue.narrows(message, state):
            # "Can you recommend one with Brad Pitt?" while thrillers were asked for.
            result = self.dialogue.narrow(message, state)
            logger.info("Recommendation dialogue narrowed to a person")
        elif asks and (
            state is None
            or self._starts_over(message, state)
            or (not _attending(conversation) and not self.dialogue.takes_up(message))
        ):
            # A new request, or one that names other films, starts a new dialogue, which
            # keeps the films the room has seen or been recommended. So does a request
            # after the user closed the dialogue or the room talked about something else
            # ("Can you recommend a movie?" after a movie question), unless it takes the
            # dialogue up again: "Can you recommend something else?".
            result = self.dialogue.start(message, taste=state)
            logger.info("Recommendation dialogue started")
        elif state is not None:
            result = self._answer(message, conversation)
        else:
            return None
        if result is None:
            return None
        conversation.recommendation = result.state
        if result.state.shown == shown_before:
            return result.text
        return self._worded(message, result)

    def _worded(self, message: str, result: Reply) -> str:
        """A reply that recommends new films, in the words of the model (wording.py)."""
        state = result.state
        if self.writer.model is None or state.closed:
            return result.text
        phrasing = self.dialogue.phrasing
        films = [phrasing.film(film) for film in state.shown]
        liked = [phrasing.name(film) for film in state.liked]
        return self.writer.write(result.text, message, films, liked)

    def _answer(self, message: str, conversation: Conversation):
        """
        The dialogue's reply to an answer. When the rules only ask again ("Sorry, I
        didn't quite get that"), the answer is read by the model and the dialogue
        replies, from the state before, to the sentence it stands for.
        """
        state = conversation.recommendation
        attending = _attending(conversation)
        before = copy.deepcopy(state) if self.acts is not None and attending else None
        result = self.dialogue.answer(message, state, attending)
        if before is None or result is None or result.understood:
            return result
        rephrased = self.acts.read(message, conversation.last_reply or "")
        if rephrased is None or rephrased == message:
            return result
        retry = self.dialogue.answer(rephrased, before, attending)
        if retry is None or not retry.understood:
            return result
        logger.info("Dialogue answer %r read as %r", message, rephrased)
        return retry


def _attending(conversation: Conversation) -> bool:
    """
    Whether the room is in the dialogue: its last reply came from it, and the user has
    not closed it. Otherwise "yes", "either" or "thanks" are not taken as answers.
    """
    state = conversation.recommendation
    return conversation.last_was_recommendation and not state.closed
