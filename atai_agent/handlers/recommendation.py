"""
Movie recommendations, the topic of evaluation 4: where requests and their dialogue arrive.

The recommender itself is not written yet. Until it is, a request gets the fixed reply
of the small talk module and no dialogue starts.
"""

from atai_agent.conversation import Conversation
from atai_agent.handlers.smalltalk import asks_for_recommendations, recommendation_reply


class RecommendationHandler:
    """
    Answers recommendation requests and the dialogue that follows them.

    The router calls ``reply`` for every safe message that asks for recommendations
    ("I liked Heat. What should I watch next?") and, while ``conversation.recommendation``
    is set, for every later safe message of the room. That is how the recommender can
    ask clarification questions (genre, mood, actors, period) and read the answers: it
    keeps the preferences and the question it asked in ``conversation.recommendation``,
    and clears it once it has recommended. ``reply`` returns None for a message that is
    not part of its dialogue, which is then answered as a movie question.

    ``conversation`` is None when the caller keeps no conversation, as the evaluation
    scripts do; a recommendation is then given at once or not at all.
    """

    def wants(self, message: str, conversation: Conversation | None) -> bool:
        """Whether ``message`` is for the recommender: a request, or a dialogue goes on."""
        in_dialogue = conversation is not None and conversation.recommendation is not None
        return in_dialogue or asks_for_recommendations(message)

    def reply(self, message: str, conversation: Conversation | None) -> str | None:
        return recommendation_reply(message)
