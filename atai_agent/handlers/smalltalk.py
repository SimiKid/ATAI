"""
Fixed replies to small talk and to recommendation requests.

Greetings, thanks and questions about the bot itself have no answer in the knowledge
graph, so the parser would only reply that it found no movie. They get a friendly
reply that says what the bot can answer instead. Movie recommendations are planned
for evaluation 4; until then, a request gets an honest reply that they are not
available yet.

The rules are deliberately narrow: small talk must make up the whole message ("Hi!",
"Thanks a lot", "What can you do?"), so that "Hi, who directed Jaws?" still reaches
the parser. A test checks that neither rule fires on the questions of the evaluation
2 benchmark.
"""

import re

from atai_agent.handlers.phrasing import choose

_GREETING = r"(?:hi|hello|hey|hiya|howdy|greetings|yo|good (?:morning|afternoon|evening|day))"
_WELLBEING = r"(?:how are you(?: doing)?(?: today)?|how is it going|how s it going|what s up)"
_IDENTITY = (
    r"(?:who are you|what are you|what is your name|what s your name|are you a (?:bot|robot)"
    r"|who am i (?:talking|speaking) (?:to|with))"
)
_CAPABILITIES = (
    r"(?:what can you do|what can i ask(?: you)?|how can you help(?: me)?|what do you know"
    r"|what questions can you answer|what can you tell me|help|help me)"
)
_THANKS = (
    r"(?:(?:ok |okay |great |perfect |cool )?(?:thanks|thank you|thx|cheers|many thanks)"
    r"(?: a lot| so much| very much| again)?)"
)
_GOODBYE = r"(?:bye|goodbye|bye bye|see you(?: later)?|have a nice day)"
_REPEAT = (
    r"(?:(?:can|could|would) you (?:please )?(?:repeat|say) (?:that|it|this)(?: again)?"
    r"|repeat (?:that|it)|say (?:that|it) again|what did you (?:just )?say|come again"
    r"|pardon(?: me)?)(?: please)?"
)

_SMALL_TALK = re.compile(
    rf"(?:(?P<greeting>{_GREETING})(?: there| bot| again)?)?\s*"
    rf"(?:(?P<about>{_WELLBEING}|{_IDENTITY}|{_CAPABILITIES})"
    rf"|(?P<thanks>{_THANKS})|(?P<goodbye>{_GOODBYE})|(?P<repeat>{_REPEAT}))?"
)
_RECOMMENDATION = re.compile(
    r"\b(?:recommend|recommendations?|suggest|suggestions?)\b"
    r"|\bwhat (?:movie |film )?should i watch\b"
    r"|\bany good (?:movies|films)\b",
    re.IGNORECASE,
)

_EXAMPLES = (
    "Who directed 'Arrival'?",
    "Who starred in 'The Handmaiden'?",
    "When did 'Interstellar' come out?",
)
_INTRODUCTIONS = (
    "Hi! I am a movie chatbot. I can tell you who directed or starred in a movie, when it "
    "came out, its genre, its awards or its rating. For example, ask me: {example}",
    "Hello! I answer questions about movies and the people who make them: directors, cast, "
    "release dates, genres, awards and ratings. You could try: {example}",
    "Hi there! Ask me about any movie, for example who directed it, who is in it or when "
    "it was released. Something like: {example}",
)
_THANKS_REPLIES = (
    "You're welcome! Feel free to ask me anything else about movies.",
    "Glad I could help! Do you have another movie question?",
)
_GOODBYES = (
    "Goodbye! Come back whenever you have a movie question.",
    "Bye! Enjoy your next movie.",
)
# The bot does not keep the conversation, so it cannot repeat its last answer.
_REPEAT_REPLIES = (
    "Sorry, I do not keep track of our conversation, so I cannot repeat my last answer. "
    "Please ask your question again and I will answer it.",
    "I don't remember my previous message, sorry. Could you ask your question again?",
)
_RECOMMENDATION_REPLIES = (
    "Sorry, I cannot give personal recommendations yet. I can tell you about a specific "
    "movie, though: who directed it, who starred in it, when it came out or what its genre "
    "is. For example: {example}",
    "I do not recommend movies yet, sorry. What I can do is answer questions about a movie "
    "you name, such as its director, cast, genre or release date. Try: {example}",
)


def small_talk_reply(message: str) -> str | None:
    """The fixed reply to a greeting, thanks or a question about the bot, or None."""
    text = _normalize(message)
    if not text:
        return None
    found = _SMALL_TALK.fullmatch(text)
    if found is None or not any(found.groupdict().values()):
        return None
    if found["thanks"]:
        return choose(_THANKS_REPLIES, message, "thanks")
    if found["goodbye"]:
        return choose(_GOODBYES, message, "goodbye")
    if found["repeat"]:
        return choose(_REPEAT_REPLIES, message, "repeat")
    example = choose(_EXAMPLES, message, "example")
    return choose(_INTRODUCTIONS, message, "introduction").format(example=example)


def recommendation_reply(message: str) -> str | None:
    """The fixed reply to a request for movie recommendations, or None."""
    if _RECOMMENDATION.search(message) is None:
        return None
    example = choose(_EXAMPLES, message, "example")
    return choose(_RECOMMENDATION_REPLIES, message, "recommendation").format(example=example)


def _normalize(message: str) -> str:
    """Lower case, apostrophes and punctuation as spaces: "What's up?!" -> "what s up"."""
    return " ".join(re.sub(r"[^\w\s]", " ", message.lower()).split())
