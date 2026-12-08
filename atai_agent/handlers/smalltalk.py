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
2 benchmark. Small talk before a question ("Perfect, thanks! Who directed Alien?") is
split from it (lead_in), so that the question is read without words that may be
titles ("Perfect").
"""

import re
from dataclasses import dataclass

from atai_agent.handlers.phrasing import choose, example_question

_GREETING = r"(?:hi|hello|hey|hiya|howdy|greetings|yo|good (?:morning|afternoon|evening|day))"
_WELLBEING = (
    r"(?:how are (?:you|u|ya)(?: doing)?(?: today)?|how is it going|how s it going|what s up"
    r"|(?:and|what about|how about) you|how (?:is|s|was) your day(?: going| been)?(?: so far)?"
    r"|how have you been|how do you do|how are things|what s new|you good)"
)
# The user offering help to the bot: "What can I do for you?", "Can I help you?"
_OFFER = (
    r"(?:what can i do for you|(?:can|may|how can) i help you(?: with anything)?"
    r"|do you need (?:any )?help|is there anything i can do for you)"
)
_IDENTITY = (
    r"(?:who are you|what are you|what is your name|what s your name|are you a (?:bot|robot)"
    r"|who am i (?:talking|speaking) (?:to|with))"
)
_CAPABILITIES = (
    r"(?:what can (?:you|u) do|what can i ask(?: you)?|how can you help(?: me)?|what do you know"
    r"|what questions can you answer|what can you tell me|help|help me"
    # "what features do you have", and as typed in a hurry: "what features can do you have".
    r"|what (?:features|functions|functionalities|capabilities|skills|abilities|options)"
    r"(?: (?:can|do|does|you|u|have|offer|support|provide))*"
    r"|what are your (?:features|functions|functionalities|capabilities|skills|abilities))"
)
# Which languages the bot speaks: "do you speak French?", "parlez vous français?".
_LANGUAGES = (
    r"(?:english|french|german|swiss german|italian|spanish|portuguese|dutch|russian|chinese"
    r"|mandarin|japanese|korean|arabic|hindi|turkish|polish|greek|romansh|fran[cç]ais|deutsch"
    r"|espa[nñ]ol|italiano|other languages|another language|any other language)"
)
_LANGUAGE = (
    rf"(?:(?:do|can) (?:you|u) (?:speak|understand|talk|talk in|answer in|reply in|write in)"
    rf" {_LANGUAGES}|parlez vous \w+|parles tu \w+|sprechen sie \w+|sprichst du \w+"
    rf"|hablas \w+|habla usted \w+|parli \w+)"
)
# "Are you a human?", "who made you?": about the bot itself.
_NATURE = (
    r"(?:are you (?:a |an )?(?:human|real person|person|robot|bot|ai|chatgpt|gpt|machine)"
    r"|are you real)"
)
_MAKER = r"(?:who (?:made|created|built|programmed|developed|trained) you)"
# Questions about the bot's taste: "What's your favorite movie?", "do you like horror movies?"
_TASTE = (
    r"(?:(?:what s|what is|which is) your (?:favorite|favourite) (?:movie|film|genre|actor|actress"
    r"|director)|do you (?:like|love|enjoy|watch) (?:\w+ ){0,2}(?:movies|films)"
    r"|have you seen (?:any )?(?:good )?(?:movies|films))"
)
# What the user tells about themselves, and questions about the bot's "life".
_MOOD = (
    r"(?:(?:i m|i am|i feel|feeling) (?:(?:so|very|really|a bit|quite|pretty) )?(?:sad|tired"
    r"|happy|excited|stressed|sleepy|exhausted|lonely|fine|good|great|okay|ok|well)"
    r"(?: today| tonight| right now)?"
    r"|i (?:had|have had) (?:a|such a) (?:long|bad|rough|tough|hard|good|great|nice) day)"
)
_MEETING = r"(?:(?:nice|pleased|good|great|glad) to meet you(?: too)?)"
# "Call me a taxi" asks for something else than "call me Sam".
_NAME = (
    r"(?:(?:my name is|my name s|i m called|i am called"
    r"|call me(?! (?:a|an|the|back|later|now|when|if|tomorrow|please)\b)) [a-z]+(?: [a-z]+)?)"
)
_PERSONAL = (
    r"(?:how old are you|where are you from|where do you live|when were you (?:born|made|built)"
    r"|do you have (?:a |any )?(?:name|family|friends|feelings|hobbies|body|pets?)"
    r"|do you (?:ever )?(?:sleep|eat|dream|get tired|get bored)(?: (?:of|about) \w+(?: \w+)?)?"
    r"|(?:what s|what is|which is) your (?:favorite|favourite) (?:colou?r|food|song|book|animal"
    r"|number|season|sport|drink|music|place|game)"
    r"|are you (?:happy|sad|alive|tired|ok|okay|bored))"
)
_BORED = r"(?:i m (?:so |very )?bored|i am (?:so |very )?bored|so bored)"
_JOKE = r"(?:tell me a joke|(?:say|tell me) something funny|make me laugh)"
_THANKS = (
    r"(?:(?:ok |okay |great |perfect |cool )?(?:thanks|thank you|thx|cheers|many thanks)"
    r"(?: a lot| so much| very much| again)?"
    r"(?: (?:that|it|this) (?:was|is) (?:very |so |really )?(?:helpful|useful|great|nice|perfect"
    r"|awesome|interesting))?)"
)
# Praise for the bot, and words that only acknowledge the last reply.
_PRAISE = (
    r"(?:you re|you are|ur) (?:(?:so|very|really|pretty|quite|the) )?(?:awesome|great|amazing"
    r"|cool|nice|helpful|smart|clever|funny|fun|kind|sweet|brilliant|best|the best)"
    r"|good (?:bot|job)|nice (?:bot|job|one)|well done|great job"
)
_ACKNOWLEDGEMENT_WORD = (
    r"(?:ok|okay|k|cool|nice|great|good|lol|haha|hahaha|hehe|lmao|hmm+|wow|alright|all right"
    r"|got it|i see|interesting|awesome|perfect|sure|yes|no|yeah|nope|oh|ah|true|noted"
    r"|that s (?:(?:so|very|really|pretty) )?(?:cool|great|nice|interesting|good|awesome|funny"
    r"|amazing|fine|ok|okay|helpful|fair)|sounds (?:good|great|cool|interesting|fine|nice)"
    r"|makes sense|fair enough|good to know)"
)
# Up to three in a row: "ok cool", "haha nice", "oh i see".
_ACKNOWLEDGEMENT = rf"(?:{_ACKNOWLEDGEMENT_WORD}(?: {_ACKNOWLEDGEMENT_WORD}){{0,2}})"
_APOLOGY_WORD = r"(?:sorry|my bad|oops|my mistake|i m sorry|i am sorry)"
# "sorry, my bad", "oops sorry about that"
_APOLOGY = rf"(?:{_APOLOGY_WORD}(?: {_APOLOGY_WORD})?(?: (?:about that|for that))?)"
_FAREWELL = (
    r"(?:bye|goodbye|bye bye|see you(?: later)?|have a nice day|good night|goodnight"
    r"|see ya|take care)"
)
# A farewell may follow thanks or an acknowledgement: "thanks bye", "ok goodbye".
_GOODBYE = rf"(?:(?:{_THANKS}|{_ACKNOWLEDGEMENT}) )?{_FAREWELL}"
# What a request to repeat may name: "that", "your last answer".
_LAST_REPLY = r"(?:that|it|this|what you said|(?:your|the) (?:last )?(?:answer|message|reply))"
_REPEAT = (
    rf"(?:(?:please )?(?:can|could|would) you (?:please )?repeat(?: {_LAST_REPLY})?(?: again)?"
    rf"|(?:can|could|would) you (?:please )?say {_LAST_REPLY} again"
    rf"|(?:please )?repeat(?: {_LAST_REPLY})?|say (?:that|it) again|say again"
    r"|what did you (?:just )?say|what was that|come again|pardon(?: me)?)(?: please)?"
)

_SMALL_TALK = re.compile(
    rf"(?:(?P<greeting>{_GREETING})(?: there| bot| again)?)?\s*"
    # A word that only starts the sentence: "So, how is your day going?"
    r"(?:(?:so|well|and|but|oh) (?=\w))?"
    rf"(?:(?P<wellbeing>{_WELLBEING})|(?P<identity>{_IDENTITY})|(?P<capabilities>{_CAPABILITIES})"
    rf"|(?P<offer>{_OFFER})|(?P<nature>{_NATURE})|(?P<maker>{_MAKER})|(?P<taste>{_TASTE})"
    rf"|(?P<bored>{_BORED})|(?P<joke>{_JOKE})|(?P<praise>{_PRAISE})|(?P<apology>{_APOLOGY})"
    rf"|(?P<language>{_LANGUAGE})|(?P<mood>{_MOOD})|(?P<meeting>{_MEETING})|(?P<name>{_NAME})"
    rf"|(?P<personal>{_PERSONAL})"
    rf"|(?P<thanks>{_THANKS})|(?P<goodbye>{_GOODBYE})|(?P<repeat>{_REPEAT})"
    rf"|(?P<acknowledgement>{_ACKNOWLEDGEMENT}))?"
)
_RECOMMENDATION = re.compile(
    r"\b(?:recommend|recommendations?|suggest|suggestions?)\b"
    r"|\bwhat (?:movie |film |else )?(?:should|could|can) i (?:watch|see)\b"
    r"|\bany good (?:movies|films)\b"
    # "what other similar movies could I watch?", "which films should I see next?"
    r"|\b(?:what|which) (?:(?:other|else|similar|more|good|kind of) )*(?:movies?|films?) "
    r"(?:could|should|can|would|do) (?:i|you) (?:watch|see|try|recommend|suggest)\b"
    r"|\bsimilar (?:movies|films)\b|\b(?:movies|films|something|anything) similar to\b"
    # "Give me a good comedy to watch", "something to watch tonight"
    r"|\b(?:give|show|find|get) me (?:a |an |some )?(?:\w+ ){0,2}to watch\b"
    r"|\bsomething (?:good |nice |fun )?to watch\b"
    # "I'm looking for a good horror movie", "in the mood for some comedies"
    r"|\b(?:looking for|in the mood for)\s+(?:a|an|some)\s+(?:[\w-]+\s+){0,3}"
    r"(?:movies?|films?|comed(?:y|ies)|thrillers?|dramas?)\b"
    # "I want a Korean thriller", "I'd like to watch a comedy", "I want a list of good
    # horror movies"; "I want a list of the movies of Nolan" asks for facts.
    r"|\bi(?: want|(?:'d|’d| would) like| wanna| feel like)(?: to (?:watch|see))?\s+"
    r"(?:a|an|some|something)\s+"
    r"(?!list of\s+(?:[\w-]+\s+){0,2}(?:movies|films)\s+"
    r"(?:of|by|with|directed|starring|featuring|that)\b)"
    r"(?:list of\s+)?(?:[\w-]+\s+){0,3}"
    r"(?:movies?|films?|comed(?:y|ies)|thrillers?|dramas?|westerns?|horror|cartoons?"
    r"|animation|documentar(?:y|ies)|musicals?)\b"
    # "Surprise me with a movie", "movies like Inception", "something like Heat but newer"
    r"|\bsurprise me\b"
    r"|\b(?:something|anything|movies?|films?) (?:a bit |kind of )?like\b"
    r"(?! (?:it|that|this|them|to)\b)"
    # "I like Wes Anderson movies", "I really love horror films"
    r"|\bi (?:really |also |just )?(?:like|love|enjoy|adore)d? (?:[\w-]+ ){0,3}(?:movies|films)\b"
    # "What are the best movies of all time?", "top 10 films"
    r"|\b(?:best|greatest|top(?: \d+)?) (?:[\w-]+ ){0,2}(?:movies|films)\b",
    re.IGNORECASE,
)

_INTRODUCTIONS = (
    "Hi! I can answer questions about movies, recommend films you might like and explain "
    "the EU AI Act. What would you like to do?",
    "Hello! Ask me about a movie, ask me for a recommendation, or ask me about AI ethics "
    "and regulation.",
    "Hi there! Movie questions, recommendations or the AI Act: what can I do for you?",
)
_WELLBEING_REPLIES = (
    "I'm doing great, thanks for asking! How about you?",
    "All good on my side, thank you. What's on your mind?",
    "Pretty good, thanks! How are you?",
)
_IDENTITY_REPLIES = (
    "I'm a movie chatbot: I know a lot about films and the people who make them, I can "
    "recommend movies, and I know the EU AI Act.",
    "I'm a chatbot for movie questions and recommendations, and for questions on AI "
    "ethics and regulation.",
)
# The one kind of small talk whose reply ends with an example question: the user asks
# what to ask.
_CAPABILITY_REPLIES = (
    "I can tell you who directed or starred in a movie, when it came out, its genre, its "
    "awards or its rating, recommend movies like the ones you enjoyed, and answer questions "
    "on AI ethics and regulation from the EU AI Act. Ask me for example: {example}",
    "I answer questions about movies and the people who make them, and about AI ethics and "
    "regulation. I can also count and compare, as in 'How many movies did Christopher Nolan "
    "direct?'. Try: {example}",
)
_OFFER_REPLIES = (
    "That's kind of you! I'm the one here to help, though.",
    "Thanks for offering! I'm here to help you, not the other way around.",
)
_NATURE_REPLIES = (
    "No, I'm not a person. I'm a chatbot that knows a lot about movies.",
    "I'm a chatbot, not a human, but I'm happy to chat.",
)
_MAKER_REPLIES = (
    "Two students built me for a university course on artificial intelligence.",
    "I was made by two students as their project for an AI course.",
)
_TASTE_REPLIES = (
    "I don't have favorites of my own, but I'd be happy to find one for you: tell me a "
    "movie you enjoyed.",
    "I don't watch movies myself, but I know quite a lot about them.",
)
_BORED_REPLIES = (
    "How about a movie, then? Tell me one you enjoyed and I'll find similar ones.",
    "Maybe a good movie would help. Name a genre or a film you liked and I'll suggest something.",
)
# How the user feels: a bad mood gets the offer of a movie, a good one is only welcomed.
_MOOD_REPLIES = (
    "Sorry to hear that. If a movie would help, name one you enjoyed and I'll suggest "
    "similar ones.",
    "I hear you. A good movie might be just the thing: tell me a few you liked and I'll "
    "suggest some.",
)
_GOOD_MOOD_REPLIES = (
    "Glad to hear it!",
    "That's great to hear!",
)
_GOOD_MOOD = re.compile(r"\b(?:happy|excited|fine|good|great|okay|ok|well|nice)\b")
_MEETING_REPLIES = (
    "Nice to meet you too!",
    "Likewise, nice to meet you!",
)
_NAME_REPLIES = (
    "Nice to meet you!",
    "Welcome, nice to meet you!",
)
_PERSONAL_REPLIES = (
    "I'm a chatbot, so there isn't much of a life to tell about, I'm afraid.",
    "As a chatbot I have none of that, I'm afraid.",
)
_JOKE_REPLIES = (
    "I tried to write a joke about movie sequels, but it wasn't as good as the first one.",
    "I'd tell you a joke about a film that hasn't been released yet, but nobody would get it.",
)
_PRAISE_REPLIES = (
    "Thank you, that's kind!",
    "Thanks, glad you think so!",
)
# Acknowledgements: a laugh, a pause to think, or anything else ("ok cool", "got it").
_LAUGH_REPLIES = ("Glad that made you smile!", "Haha, glad you liked it!")
_LAUGH = re.compile(r"\b(?:lol|haha\w*|hehe|lmao)\b")
_PAUSE_REPLIES = ("Take your time.", "No rush.")
_PAUSE = re.compile(r"^(?:hmm+|hm+|um+|uh+|well)$")
_ACKNOWLEDGEMENT_REPLIES = (
    "Alright!",
    "Great!",
    "Sure thing.",
    "Let me know if there's anything else.",
)
_APOLOGY_REPLIES = (
    "No worries!",
    "No problem at all.",
    "That's alright!",
)
_THANKS_REPLIES = (
    "You're welcome!",
    "Glad I could help!",
    "My pleasure!",
    "Anytime!",
)
_GOODBYES = (
    "Goodbye! Enjoy your next movie.",
    "Bye! Have a nice day.",
    "See you!",
)
_LANGUAGE_REPLIES = (
    "I only speak English, sorry.",
    "I answer in English only, I'm afraid.",
)
# The bot does not keep the conversation, so it cannot repeat its last answer.
_REPEAT_REPLIES = (
    "Sorry, I do not keep track of our conversation, so I cannot repeat my last answer. "
    "Please ask your question again and I will answer it.",
    "I don't remember my previous message, sorry. Could you ask your question again?",
)
# A message that names nothing the bot knows and asks nothing it can answer ("i like
# pizza"), when the language model cannot write the reply.
_OTHER_REPLIES = (
    "I'm not sure what to say to that.",
    "I don't have an answer to that one, I'm afraid.",
    "Hmm, I'm not sure what to say to that, but I'm all ears for movie questions.",
)
# What the reply to a question says first when small talk came before it.
_LEAD_IN_REPLIES = {
    "greeting": ("Hi!", "Hello!"),
    "thanks": ("You're welcome!", "My pleasure!", "Glad it helped!"),
    "apology": ("No problem!", "No worries!"),
    "praise": ("Thank you!", "Thanks!"),
    "meeting": ("Nice to meet you too!",),
}
# Small talk that may come before a question, the kind answered first when there are
# several ("Ok, perfect thanks!").
_LEAD_IN_ORDER = ("thanks", "apology", "praise", "meeting", "greeting", "acknowledgement")
_LEAD_IN_KINDS = frozenset(_LEAD_IN_ORDER)
# Where small talk before a question may end: "Thanks a lot, that was helpful. Who ...".
_LEAD_IN_END = re.compile(r"[,.!?;:]+\s*|\s+-+\s+")
# Words that answer a question of the bot, which must reach the dialogue with what
# follows them: "no, I don't like her", "yes, he is good!".
_ANSWER_WORDS = frozenset("yes yeah yep yup no nope nah sure not".split())

_RECOMMENDATION_REPLIES = (
    "Sorry, I cannot give personal recommendations yet. I can tell you about a specific "
    "movie, though: who directed it, who starred in it, when it came out or what its genre "
    "is. For example: {example}",
    "I do not recommend movies yet, sorry. What I can do is answer questions about a movie "
    "you name, such as its director, cast, genre or release date. Try: {example}",
)


# A question in French, German, Italian or Spanish: it starts with a question word of
# that language and has an accented letter or a function word of it, which English
# questions starting with a title do not have.
_FOREIGN_QUESTION_WORD = re.compile(
    r"[\s¿¡]*(?:qui|que|quel|quelle|quels|quelles|quand|où|combien|wer|wann|wie|welche[rmns]?"
    r"|chi|quando|dove|quale|quién|qué|cuándo|dónde|cuál|cuántos?)\b",
    re.IGNORECASE,
)
_FOREIGN_SIGN = re.compile(
    r"[àâçéèêëîïôûùäöüßáíóúñ]|\b(?:le|la|les|des|du|est|une|un|der|die|das|ist|hat|il|di"
    r"|del|ha|el|los|las|es)\b",
    re.IGNORECASE,
)
_OTHER_LANGUAGE_REPLY = "Sorry, I only understand questions in English."

# The reply to each kind of small talk; a greeting alone gets an introduction.
_REPLIES = {
    "wellbeing": _WELLBEING_REPLIES,
    "identity": _IDENTITY_REPLIES,
    "capabilities": _CAPABILITY_REPLIES,
    "offer": _OFFER_REPLIES,
    "nature": _NATURE_REPLIES,
    "maker": _MAKER_REPLIES,
    "taste": _TASTE_REPLIES,
    "bored": _BORED_REPLIES,
    "joke": _JOKE_REPLIES,
    "praise": _PRAISE_REPLIES,
    "apology": _APOLOGY_REPLIES,
    "acknowledgement": _ACKNOWLEDGEMENT_REPLIES,
    "language": _LANGUAGE_REPLIES,
    "mood": _MOOD_REPLIES,
    "meeting": _MEETING_REPLIES,
    "name": _NAME_REPLIES,
    "personal": _PERSONAL_REPLIES,
    "thanks": _THANKS_REPLIES,
    "goodbye": _GOODBYES,
    "repeat": _REPEAT_REPLIES,
}


@dataclass(frozen=True)
class SmallTalk:
    """A small-talk message: what kind it is, and the fixed reply to it."""

    kind: str
    reply: str


def small_talk(message: str) -> SmallTalk | None:
    """The kind of a greeting, thanks or question about the bot with its fixed reply, or None."""
    if not message.strip():
        return None
    text = _normalize(message)
    if not text:
        # Only emojis or punctuation ("👋", ":)"): taken as a greeting.
        reply = choose(_INTRODUCTIONS, "greeting").format(example=example_question())
        return SmallTalk("greeting", reply)
    found = _SMALL_TALK.fullmatch(text)
    if found is None or not any(found.groupdict().values()):
        return None
    kind = next((kind for kind in _REPLIES if found[kind]), "greeting")
    replies = _REPLIES.get(kind, _INTRODUCTIONS)
    if kind == "mood" and _GOOD_MOOD.search(text):
        replies = _GOOD_MOOD_REPLIES
    elif kind == "acknowledgement":
        replies = (
            _LAUGH_REPLIES
            if _LAUGH.search(text)
            else _PAUSE_REPLIES
            if _PAUSE.match(text)
            else _ACKNOWLEDGEMENT_REPLIES
        )
    return SmallTalk(kind, choose(replies, kind).format(example=example_question()))


def lead_in(message: str) -> tuple[SmallTalk | None, str]:
    """
    Small talk at the start of a message, and the rest of it: "Perfect, thanks! Who
    directed Alien?" gives the thanks and "Who directed Alien?". The longest such start
    is taken ("Thanks a lot, that was helpful. Who starred in it?"), and several may
    follow each other ("Ok, perfect thanks! Who directed Alien?"). (None, message) when
    the message does not start with small talk, or is nothing else.
    """
    chats = []
    rest = message
    while (found := _first_lead_in(rest))[0] is not None:
        chats.append(found[0])
        rest = found[1]
    if not chats:
        return None, message
    # "Ok, perfect thanks! Who ...": the thanks are answered, not the "ok".
    return min(chats, key=lambda chat: _LEAD_IN_ORDER.index(chat.kind)), rest


def _first_lead_in(message: str) -> tuple[SmallTalk | None, str]:
    """The longest small talk at the start of a message, and the rest; (None, message)."""
    if small_talk(message) is not None:
        return None, message
    found: tuple[SmallTalk | None, str] = (None, message)
    for end in _LEAD_IN_END.finditer(message):
        head, rest = message[: end.start()], message[end.end() :].strip()
        if not rest:
            break
        chat = small_talk(head)
        if (
            chat is None
            or chat.kind not in _LEAD_IN_KINDS
            or _ANSWER_WORDS & set(_normalize(head).split())
        ):
            continue
        found = (chat, rest)
    return found


def lead_in_reply(kind: str) -> str:
    """What a reply says first after small talk of ``kind``: "You're welcome!"; or ""."""
    replies = _LEAD_IN_REPLIES.get(kind)
    return choose(replies, f"lead-in {kind}") if replies else ""


def other_reply() -> str:
    """The fixed reply to a message that names nothing the bot knows and asks nothing."""
    return choose(_OTHER_REPLIES, "other").format(example=example_question())


def small_talk_reply(message: str) -> str | None:
    """The fixed reply to a greeting, thanks or a question about the bot, or None."""
    found = small_talk(message)
    return found.reply if found is not None else None


def other_language_reply(message: str) -> str | None:
    """The reply to a question asked in another language than English, or None."""
    if _FOREIGN_QUESTION_WORD.match(message) and _FOREIGN_SIGN.search(message):
        return _OTHER_LANGUAGE_REPLY.format(example=example_question())
    return None


def asks_for_recommendations(message: str) -> bool:
    """Whether a message asks for movie recommendations ("What should I watch tonight?")."""
    return _RECOMMENDATION.search(message) is not None


def recommendation_reply(message: str) -> str | None:
    """The fixed reply to a request for movie recommendations, or None."""
    if not asks_for_recommendations(message):
        return None
    return choose(_RECOMMENDATION_REPLIES, "recommendation").format(example=example_question())


def asks_to_repeat(message: str) -> bool:
    """Whether a message only asks to repeat the last answer ("Can you repeat that?")."""
    found = _SMALL_TALK.fullmatch(_normalize(message))
    return found is not None and found["repeat"] is not None


def _normalize(message: str) -> str:
    """Lower case, apostrophes and punctuation as spaces: "What's up?!" -> "what s up"."""
    return " ".join(re.sub(r"[^\w\s]", " ", message.lower()).split())
