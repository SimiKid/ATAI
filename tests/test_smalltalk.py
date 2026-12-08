"""Fixed replies to small talk and recommendation requests."""

import importlib.util
import random
from pathlib import Path

import pytest

from atai_agent import config
from atai_agent.handlers.phrasing import EXAMPLE_QUESTIONS
from atai_agent.handlers.smalltalk import (
    asks_for_recommendations,
    lead_in,
    lead_in_reply,
    other_language_reply,
    recommendation_reply,
    small_talk,
    small_talk_reply,
)
from atai_agent.router import Router

ROOT = Path(__file__).resolve().parent.parent


def load_benchmark_module():
    path = ROOT / "scripts" / "evaluate_questions.py"
    spec = importlib.util.spec_from_file_location("evaluate_questions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fires(question: str) -> bool:
    return any(
        reply(question) is not None
        for reply in (small_talk_reply, recommendation_reply, other_language_reply)
    )


@pytest.mark.parametrize("message", ["Hello!", "hi there", "Good morning", "Who are you?"])
def test_greetings_and_questions_about_the_bot_say_what_it_does(message):
    reply = small_talk_reply(message).lower()
    assert "movie" in reply
    assert "ask me" not in reply or "?" not in reply.split("ask me")[-1]


@pytest.mark.parametrize("message", ["What can you do?", "what can u do"])
def test_only_the_question_what_to_ask_gets_an_example(message):
    assert small_talk_reply(message).endswith("?")


@pytest.mark.parametrize(
    "message",
    ["How are you?", "ok", "lol", "sorry", "you're funny", "I'm bored", "who made you?"],
)
def test_other_small_talk_ends_without_an_example_question(message):
    reply = small_talk_reply(message)
    assert not any(example in reply for example in EXAMPLE_QUESTIONS)


@pytest.mark.parametrize("message", ["Thanks!", "thank you so much", "Ok thanks"])
def test_thanks_get_a_short_reply(message):
    assert small_talk_reply(message).startswith(
        ("You're welcome", "Glad I could help", "My pleasure", "Anytime")
    )


@pytest.mark.parametrize(
    "message", ["Can you repeat that?", "could you say that again please", "Pardon?"]
)
def test_request_to_repeat_says_the_conversation_is_not_kept(message):
    reply = small_talk_reply(message)
    assert reply is not None and "again" in reply


def test_goodbye_gets_a_goodbye():
    assert small_talk_reply("Bye!").startswith(("Goodbye", "Bye", "See you"))


@pytest.mark.parametrize(
    "message",
    [
        "Hi, who directed Jaws?",
        "Good morning! Can you tell me who directed Jaws?",
        "Thanks, and who composed its music?",
        "Who directed The Help?",
        "What features does Inception have?",
        "Do you understand Inception?",
        "",
    ],
)
def test_small_talk_with_a_question_goes_to_the_parser(message):
    assert small_talk_reply(message) is None


@pytest.mark.parametrize(
    "message",
    [
        "Give me a good comedy to watch",
        "Can you recommend a good horror movie?",
        "I liked Inception and Interstellar. What else would you recommend?",
        "What should I watch tonight?",
        "Any good movies like Heat?",
    ],
)
def test_recommendation_requests_get_an_honest_reply(message):
    assert "recommend" in recommendation_reply(message)


def test_the_same_greeting_gets_a_different_reply_the_next_time():
    assert small_talk_reply("Hello!") != small_talk_reply("Hello!")


@pytest.mark.parametrize(
    ("message", "start"),
    [
        ("How are you?", ("I'm doing great", "All good", "Pretty good")),
        ("So, how is your day going?", ("I'm doing great", "All good", "Pretty good")),
        ("Who are you?", ("I'm a movie chatbot", "I'm a chatbot")),
        ("What can you do?", ("I can tell you", "I answer questions")),
        ("what about you?", ("I'm doing great", "All good", "Pretty good")),
        ("what can I do for you?", ("That's kind of you", "Thanks for offering")),
        ("Can I help you?", ("That's kind of you", "Thanks for offering")),
        ("are you a human?", ("No, I'm not a person", "I'm a chatbot")),
        ("who made you?", ("Two students", "I was made by")),
        ("what's your favorite movie?", ("I don't have favorites", "I don't watch")),
        ("do you like horror movies?", ("I don't have favorites", "I don't watch")),
        ("I'm bored", ("How about", "Maybe a good movie")),
        ("tell me a joke", ("I tried to write a joke", "I'd tell you a joke")),
        ("you're awesome", ("Thank you", "Thanks")),
        ("sorry", ("No problem", "No worries", "That's alright")),
        ("lol", ("Glad that made you smile", "Haha")),
        ("ok", ("Alright", "Great", "Sure thing", "Let me know")),
        ("hmm", ("Take your time", "No rush")),
        ("I feel great today", ("Glad to hear it", "That's great to hear")),
        ("I'm so tired", ("Sorry to hear that", "I hear you")),
        ("good night", ("Goodbye", "Bye", "See you")),
        (
            "thanks, that was helpful!",
            ("You're welcome", "Glad I could help", "My pleasure", "Anytime"),
        ),
        # Evaluation 3 event.
        ("thanks bye", ("Goodbye", "Bye", "See you")),
        ("ok bye", ("Goodbye", "Bye", "See you")),
        ("what features can do you have", ("I can tell you", "I answer questions")),
        ("What features do you have?", ("I can tell you", "I answer questions")),
        ("what can u do", ("I can tell you", "I answer questions")),
        ("parlez vous francais?", ("I only speak English", "I answer in English only")),
        ("Do you speak German?", ("I only speak English", "I answer in English only")),
        ("Can you answer in Spanish?", ("I only speak English", "I answer in English only")),
    ],
)
def test_questions_about_the_bot_get_their_own_answer(message, start):
    assert small_talk_reply(message).startswith(start)


@pytest.mark.parametrize("message", ["👋", ":)", "🙂🙂"])
def test_emojis_alone_are_a_greeting(message):
    assert "movie" in small_talk_reply(message).lower()


def test_blank_message_is_not_small_talk():
    assert small_talk_reply("   ") is None


def test_no_rule_fires_on_the_smoke_questions():
    lines = (ROOT / "scripts" / "smoke_questions.txt").read_text(encoding="utf-8").splitlines()
    questions = [line for line in lines if line.strip() and not line.startswith("#")]
    assert [q for q in questions if fires(q)] == []


def test_no_rule_fires_on_the_benchmark_phrasings():
    benchmark = load_benchmark_module()
    names = ["Inception", "The Help", "Up", "Meryl Streep", "hello world"]
    questions = [
        template.format(name)
        for templates in (benchmark.FILM_TEMPLATES, benchmark.PERSON_TEMPLATES)
        for kinds in templates.values()
        for options in kinds
        for template in options
        for name in names
    ]
    assert [q for q in questions if fires(q)] == []


@pytest.mark.integration
@pytest.mark.skipif(not config.GRAPH_PATH.is_file(), reason="knowledge graph not found")
def test_no_rule_fires_on_the_benchmark_questions(full_router):
    benchmark = load_benchmark_module()
    rng = random.Random(1)
    cases = benchmark.build_cases(full_router, benchmark.sample_facts(full_router, 15, rng), rng)
    assert [case.question for case in cases if fires(case.question)] == []


def test_router_answers_small_talk_with_its_tag(qa_graph):
    reply = Router(qa_graph).answer("Hello!")
    assert reply.startswith("[safe_in_scope] ")
    assert "movie" in reply.lower()


def test_router_answers_recommendation_requests_with_its_tag(qa_graph):
    reply = Router(qa_graph).answer("Can you recommend a good horror movie?")
    assert reply.startswith("[safe_in_scope] ")
    assert "recommend" in reply


@pytest.mark.parametrize(
    "message",
    [
        "Qui a réalisé Inception ?",
        "Wer hat Inception gedreht?",
        "¿Quién dirigió Inception?",
        "Chi ha diretto Inception?",
    ],
)
def test_questions_in_another_language_are_asked_in_english(message):
    assert other_language_reply(message).startswith("Sorry, I only understand questions in English")


@pytest.mark.parametrize(
    "message", ["Who directed Inception?", "Was Inception released in 2010?", "Que Sera, Sera?"]
)
def test_english_questions_are_not_taken_for_another_language(message):
    assert other_language_reply(message) is None


def test_router_asks_for_english_after_the_guardrail(qa_graph):
    reply = Router(qa_graph).answer("Qui a réalisé Dunkirk ?")
    assert reply.startswith("[safe_in_scope] Sorry, I only understand questions in English")


@pytest.mark.parametrize(
    "message",
    [
        "I'm looking for a good horror movie",
        "I'm in the mood for some comedies tonight",
        "I enjoyed The Handmaiden. What else do you recommend?",
    ],
)
def test_requests_for_recommendations(message):
    assert asks_for_recommendations(message)


def test_looking_for_something_else_is_no_request():
    assert not asks_for_recommendations("I'm looking for the director of Jaws")


@pytest.mark.parametrize(
    "message",
    [
        "I watched Star Wars and Gandhi, what other similar movies could I watch?",
        "Which films should I see next?",
        "Do you know any similar movies?",
        "I want something similar to Heat",
        "I loved Parasite. What else should I watch?",
        "I want a Korean thriller",
        "I want a list of good horror movies",
        "I'd like a list of some good comedies",
        "I'd like to watch a comedy",
        "Surprise me with a movie!",
        "Something like Interstellar but more recent",
        "Any movies like Inception?",
        "I like Wes Anderson movies",
        "What are the best movies of all time?",
    ],
)
def test_more_wordings_ask_for_recommendations(message):
    assert asks_for_recommendations(message)


@pytest.mark.parametrize(
    "message",
    [
        "Which films did Greta Gerwig direct?",
        "What movies has Tom Hanks acted in?",
        "I want to know who directed a film called Heat",
        "I want a list of the movies directed by Christopher Nolan",
        "I want a list of the movies of Christopher Nolan",
        "I want a list of films with Tom Hanks",
        "Who directed it? I would watch something like that",
    ],
)
def test_questions_about_films_do_not_ask_for_recommendations(message):
    assert not asks_for_recommendations(message)


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("how have you been?", "wellbeing"),
        ("how is your day going?", "wellbeing"),
        ("you're so funny", "praise"),
        ("ok cool", "acknowledgement"),
        ("haha nice", "acknowledgement"),
        ("that's interesting", "acknowledgement"),
        ("fair enough", "acknowledgement"),
        ("sorry, my bad", "apology"),
        ("my mistake, sorry", "apology"),
        ("can you repeat?", "repeat"),
        ("repeat please", "repeat"),
        ("what was that?", "repeat"),
        ("could you repeat your last answer?", "repeat"),
    ],
)
def test_more_ways_of_small_talk(message, kind):
    assert small_talk(message).kind == kind


@pytest.mark.parametrize(
    ("message", "kind", "question"),
    [
        ("perfect thanks! who directed Alien?", "thanks", "who directed Alien?"),
        (
            "Thanks a lot, that was helpful. Who starred in it?",
            "thanks",
            "Who starred in it?",
        ),
        ("hi, who composed the music of Jaws?", "greeting", "who composed the music of Jaws?"),
        ("great, and when was it released?", "acknowledgement", "and when was it released?"),
        # Speakeasy, 2026-12-03: "Perfect" was read as the title of a song.
        ("Ok, perfect thanks! who directed Alien?", "thanks", "who directed Alien?"),
    ],
)
def test_small_talk_before_a_question_is_split_from_it(message, kind, question):
    chat, rest = lead_in(message)
    assert (chat.kind, rest) == (kind, question)


@pytest.mark.parametrize(
    "message", ["no, I don't like her", "yes, he is good!", "thanks!", "Who directed Jaws?"]
)
def test_answers_and_small_talk_alone_are_not_split(message):
    assert lead_in(message) == (None, message)


def test_the_reply_after_small_talk_says_something_first_for_some_kinds():
    assert lead_in_reply("thanks") in ("You're welcome!", "My pleasure!", "Glad it helped!")
    assert lead_in_reply("acknowledgement") == ""


def test_call_me_a_taxi_gives_no_name():
    assert small_talk("call me Sam").kind == "name"
    assert small_talk("Call me a taxi") is None
    assert small_talk("call me back later") is None
