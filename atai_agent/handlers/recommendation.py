"""
Movie recommendations, the topic of evaluation 4: where requests and their dialogue arrive.

A request ("I enjoyed The Handmaiden and Decision to Leave. What else do you
recommend?") starts a dialogue (atai_agent/recommend/dialogue.py), whose state is kept
in the conversation of the chatroom. Other questions may come in between: the dialogue
then waits, and only a message that clearly takes it up again goes back to it.
"""

import logging

from atai_agent.conversation import Conversation
from atai_agent.handlers.smalltalk import asks_for_recommendations, recommendation_reply
from atai_agent.recommend.dialogue import Dialogue

logger = logging.getLogger(__name__)

# An answer in a dialogue is at most a sentence or two: "horror", "the second one", "I do
# not mind, but I want something short, maximum 75 min, because I don't have all
# evening". Longer messages go through the whole guardrail.
MAX_ANSWER_WORDS = 30
# An answer of at most this many words is checked by the guardrail rules alone; a longer
# one is shown to the model too, for harm asked for beside it (Router).
SHORT_ANSWER_WORDS = 12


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
        asks = asks_for_recommendations(message)
        if asks and state is not None and self.dialogue.narrows(message, state):
            # "Can you recommend one with Brad Pitt?" while thrillers were asked for.
            result = self.dialogue.narrow(message, state)
            logger.info("Recommendation dialogue narrowed to a person")
        elif asks and (
            state is None
            or self._starts_over(message, state)
            or (state.closed and not self.dialogue.takes_up(message))
        ):
            # A new request, or one that names other films, starts a new dialogue, which
            # keeps the films the room has seen or been recommended. "Can you recommend
            # something else?" takes up the dialogue the user had closed.
            result = self.dialogue.start(message, taste=state)
            logger.info("Recommendation dialogue started")
        elif state is not None:
            result = self.dialogue.answer(message, state, _attending(conversation))
        else:
            return None
        if result is None:
            return None
        conversation.recommendation = result.state
        return result.text


def _attending(conversation: Conversation) -> bool:
    """
    Whether the room is in the dialogue: its last reply came from it, and the user has
    not closed it. Otherwise "yes", "either" or "thanks" are not taken as answers.
    """
    state = conversation.recommendation
    return conversation.last_was_recommendation and not state.closed
