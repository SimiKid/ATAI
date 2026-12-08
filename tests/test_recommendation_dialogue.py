import pytest
from rdflib import RDFS, Literal, URIRef
from rdflib.namespace import XSD

from atai_agent.conversation import Conversation
from atai_agent.handlers.rag import RagHandler
from atai_agent.handlers.recommendation import RecommendationHandler
from atai_agent.kg.graph import ENTITY_NAMESPACE, KnowledgeGraph
from atai_agent.kg.labels import (
    FILM,
    HUMAN,
    INSTANCE_OF,
    PREDICATE_NAMESPACE,
    SUBCLASS_OF,
    LabelIndex,
    subclasses,
)
from atai_agent.nlu.entities import EntityLinker
from atai_agent.rag.documents import Passage, Source
from atai_agent.rag.retriever import Retriever
from atai_agent.recommend.dialogue import (
    NO_LENGTHS,
    NOT_UNDERSTOOD_FEEDBACK,
    Dialogue,
    Option,
    State,
    _answer_words,
)
from atai_agent.recommend.films import FilmRelations, Kind, Relation
from atai_agent.recommend.phrasing import Phrasing, genre_plural, join
from atai_agent.recommend.preferences import OLD_UNTIL, RECENT_FROM, PreferenceReader
from atai_agent.recommend.ratings import FilmRating, Ratings
from atai_agent.recommend.recommender import Recommender
from atai_agent.router import FINAL_TAGS, Router


def entity(name: str) -> URIRef:
    return URIRef(ENTITY_NAMESPACE + name.replace(" ", "_"))


def predicate(code: str) -> URIRef:
    return URIRef(PREDICATE_NAMESPACE + code)


GENRES = ["horror film", "mystery film", "romance film", "comedy film", "drama film"]
PLACES = {"South Korea": "P495", "Canada": "P495", "Australia": "P495", "United States": "P495"}
PEOPLE = ["Park Chan-wook", "Jordan Peele", "Tom Hanks"]

# title: (year, genres, director, cast, countries)
FILMS = {
    "The Handmaiden": (2016, ["romance film"], "Park Chan-wook", [], ["South Korea"]),
    "Decision to Leave": (
        2022,
        ["romance film", "mystery film"],
        "Park Chan-wook",
        [],
        ["South Korea"],
    ),
    "Oldboy": (2003, ["mystery film"], "Park Chan-wook", [], ["South Korea"]),
    "Thirst": (2009, ["horror film"], "Park Chan-wook", [], ["South Korea"]),
    # More of his films than one reply shows, for "more of his films".
    **{
        title: (year, ["drama film"], "Park Chan-wook", [], ["South Korea"])
        for title, year in {
            "Joint Security Area": 2000,
            "Lady Vengeance": 2005,
            "Stoker": 2013,
            "Night Fishing": 2011,
        }.items()
    },
    "Get Out": (2017, ["horror film", "mystery film"], "Jordan Peele", [], ["United States"]),
    "Us": (2019, ["horror film"], "Jordan Peele", [], ["United States"]),
    "The Witch": (2015, ["horror film", "mystery film"], None, [], ["Canada"]),
    "The Babadook": (2014, ["horror film"], None, [], ["Australia"]),
    "Sinister": (2012, ["horror film"], None, [], ["United States"]),
    "Insidious": (2010, ["supernatural horror film"], None, [], ["United States"]),
    "Big": (1988, ["comedy film"], None, ["Tom Hanks"], ["United States"]),
    "Cast Away": (2000, ["drama film"], None, ["Tom Hanks"], ["United States"]),
    **{
        f"Seoul Spring {n}": (1995 + n, ["romance film"], None, [], ["South Korea"])
        for n in range(1, 7)
    },
    # Enough other films for South Korea and horror to be specific (at most 20% of the
    # films have them), while drama and the United States are too common to count.
    **{
        f"Quiet Story {n}": (
            1950 + n,
            ["comedy film" if n <= 3 else "drama film"],
            None,
            [],
            ["United States"],
        )
        for n in range(1, 61)
    },
}


@pytest.fixture(scope="module")
def graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.add((FILM, RDFS.label, Literal("film")))
    for name in [*GENRES, "supernatural horror film", *PLACES, *PEOPLE, "Korean", "English"]:
        graph.add((entity(name), RDFS.label, Literal(name)))
    graph.add((entity("supernatural horror film"), SUBCLASS_OF, entity("horror film")))
    for name in PEOPLE:
        graph.add((entity(name), INSTANCE_OF, HUMAN))
    # Male (P21), for the pronoun of "more of his films".
    graph.add((entity("Park Chan-wook"), predicate("P21"), entity("Q6581097")))
    for title, (year, genres, director, cast, countries) in FILMS.items():
        film = entity(title)
        graph.add((film, RDFS.label, Literal(title)))
        graph.add((film, INSTANCE_OF, FILM))
        graph.add((film, predicate("P577"), Literal(f"{year}-05-01", datatype=XSD.date)))
        for genre in genres:
            graph.add((film, predicate("P136"), entity(genre)))
        if director is not None:
            graph.add((film, predicate("P57"), entity(director)))
        for actor in cast:
            graph.add((film, predicate("P161"), entity(actor)))
        for country in countries:
            graph.add((film, predicate("P495"), entity(country)))
            language = "Korean" if country == "South Korea" else "English"
            graph.add((film, predicate("P364"), entity(language)))
    return graph


@pytest.fixture(scope="module")
def ratings() -> Ratings:
    ratings = {entity(title): FilmRating(3.0, 30) for title in FILMS}
    ratings[entity("Oldboy")] = FilmRating(4.8, 60)
    ratings[entity("Thirst")] = FilmRating(1.5, 30)
    ratings[entity("Sinister")] = FilmRating(4.5, 50)
    return Ratings(ratings)


@pytest.fixture(scope="module")
def labels(graph) -> LabelIndex:
    return LabelIndex(graph)


@pytest.fixture(scope="module")
def relations(graph) -> FilmRelations:
    return FilmRelations.from_graph(graph, subclasses(graph, FILM))


@pytest.fixture(scope="module")
def reader(relations, labels) -> PreferenceReader:
    return PreferenceReader(relations, labels, EntityLinker(labels))


@pytest.fixture
def dialogue(relations, labels, reader, ratings) -> Dialogue:
    return Dialogue(
        Recommender(relations, ratings),
        reader,
        Phrasing(labels, relations),
        is_question=lambda message: message.startswith("Who "),
    )


def titles(films) -> list[str]:
    return [str(film).rsplit("/", 1)[-1].replace("_", " ") for film in films]


# --- Reading preferences ---------------------------------------------------------------


def test_liked_titles_of_a_request(reader):
    preferences = reader.read(
        "I enjoyed The Handmaiden and Decision to Leave. What else do you recommend?"
    )
    assert [titles(readings) for readings in preferences.liked] == [
        ["The Handmaiden"],
        ["Decision to Leave"],
    ]


def test_disliked_and_seen_films(reader):
    assert reader.read("I didn't like Oldboy").disliked == [(entity("Oldboy"),)]
    assert reader.read("I've already seen Oldboy").seen == [(entity("Oldboy"),)]
    assert reader.read("I liked Thirst but not Oldboy").disliked == [(entity("Oldboy"),)]


def test_genres_moods_and_periods(reader):
    preferences = reader.read("something scary from the 90s, but no comedies")
    assert preferences.wanted == [Relation(Kind.GENRE, entity("horror film"))]
    assert preferences.unwanted == [Relation(Kind.GENRE, entity("comedy film"))]
    assert (preferences.from_year, preferences.to_year) == (1990, 1999)


def test_people_in_their_role(reader):
    assert reader.read("something with Tom Hanks").wanted == [
        Relation(Kind.CAST, entity("Tom Hanks"))
    ]
    assert reader.read("a film by Park Chan-wook").wanted == [
        Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    ]


def test_countries_and_languages(reader):
    # A nationality word means the country of a film; "in Korean" means its language.
    assert reader.read("Korean films please").wanted == [
        Relation(Kind.COUNTRY, entity("South Korea"))
    ]
    assert reader.read("films in Korean please").wanted == [
        Relation(Kind.LANGUAGE, entity("Korean"))
    ]


def test_lower_case_titles_need_a_verb_when_single(reader):
    assert reader.read("i liked oldboy").liked == [(entity("Oldboy"),)]
    assert reader.read("big plans tonight").liked == []
    assert not reader.read("more of his films")


@pytest.mark.parametrize(
    ("message", "years"),
    [
        ("something recent", (RECENT_FROM, None)),
        ("older classics", (None, OLD_UNTIL)),
        ("after 2010", (2010, None)),
        ("between 1990 and 2000", (1990, 2000)),
        ("the eighties", (1980, 1989)),
        ("not too old", (1990, None)),
    ],
)
def test_periods(reader, message, years):
    preferences = reader.read(message)
    assert (preferences.from_year, preferences.to_year) == years


# --- Phrasing ---------------------------------------------------------------------------


def test_genre_plurals():
    assert genre_plural("horror film") == "horror films"
    assert genre_plural("film based on literature") == "films based on literature"
    assert genre_plural("film adaptation") == "film adaptations"
    assert genre_plural("thriller") == "thriller films"


def test_join():
    assert join(["A"]) == "A"
    assert join(["A", "B", "C"]) == "A, B and C"
    assert join(["A", "B"], "or") == "A or B"


def test_group_and_statement(labels, relations):
    phrasing = Phrasing(labels, relations)
    park = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    romance = Relation(Kind.GENRE, entity("romance film"))
    korea = Relation(Kind.COUNTRY, entity("South Korea"))
    korean = Relation(Kind.LANGUAGE, entity("Korean"))
    assert phrasing.group([romance, korea, korean]) == "romance films from South Korea"
    assert phrasing.group([park]) == "films directed by Park Chan-wook"
    assert phrasing.statement([park], 2) == "were directed by Park Chan-wook"
    assert phrasing.statement([park], 1) == "was directed by Park Chan-wook"
    assert phrasing.statement([romance], 1) == "is a romance film"
    assert phrasing.statement([korea], 2) == "are from South Korea"
    assert phrasing.film(entity("Oldboy")) == "Oldboy (2003)"


def test_relations_of_one_kind_share_a_phrase(labels, relations):
    phrasing = Phrasing(labels, relations)
    park = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    peele = Relation(Kind.DIRECTOR, entity("Jordan Peele"))
    horror = Relation(Kind.GENRE, entity("horror film"))
    mystery = Relation(Kind.GENRE, entity("mystery film"))
    assert phrasing.group([horror, park, peele]) == (
        "horror films directed by Park Chan-wook and Jordan Peele"
    )
    assert phrasing.statement([park, peele], 2) == (
        "were directed by Park Chan-wook and Jordan Peele"
    )
    assert phrasing.group([horror, mystery]) == "horror and mystery films"


def test_a_long_description_is_split_in_two(labels, relations):
    phrasing = Phrasing(labels, relations)
    park = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    romance = Relation(Kind.GENRE, entity("romance film"))
    horror = Relation(Kind.GENRE, entity("horror film"))
    korea = Relation(Kind.COUNTRY, entity("South Korea"))
    assert phrasing.split([romance, park, korea]) == ([romance, park], [korea], False)
    assert phrasing.addition([korea], 3, True) == "All three are from South Korea too."
    # What the reply already says about the liked films names the list.
    said = "Both were directed by Park Chan-wook."
    assert phrasing.split([korea, park], said, 2) == ([park], [korea], True)
    # Only a whole statement counts as said.
    said = "All three are horror films from South Korea, and two are also mystery films."
    assert phrasing.split([horror], said, 3) == ([horror], [], False)


def test_a_person_is_named_once_then_by_a_pronoun(labels, relations):
    phrasing = Phrasing(labels, relations)
    park = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    hanks = Relation(Kind.CAST, entity("Tom Hanks"))
    assert phrasing.other_films_of(park) == "Park Chan-wook's other films"
    assert phrasing.more_of(park) == "more of his films"
    # Without a gender in the graph, the name stays.
    assert phrasing.other_films_of(hanks) == "other films with Tom Hanks"
    assert phrasing.more_of(hanks) == "more films with Tom Hanks"


# --- The dialogue -----------------------------------------------------------------------


PARK_REQUEST = "I enjoyed The Handmaiden and Decision to Leave. What else do you recommend?"
HORROR_REQUEST = "I like The Witch, Get Out and The Babadook. Can you recommend some movies?"


def test_a_request_gets_a_question_built_from_what_the_films_share(dialogue):
    reply = dialogue.start(PARK_REQUEST)
    # The director the liked films share is the reason for the list: he is named once,
    # then by a pronoun.
    assert "Park Chan-wook's other films" in reply.text
    assert reply.text.count("Park Chan-wook") == 1
    assert "more of his films" in reply.text
    assert "other romance films from South Korea" in reply.text
    # His films are recommended beside the question, the best rated first.
    assert reply.state.options is not None
    assert titles(reply.state.shown)[0] == "Oldboy"
    assert "Oldboy (2003)" in reply.text


def test_choosing_the_person(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    first = set(state.shown)
    reply = dialogue.answer("more of his films", state)
    # The director was named in the reply before, so the list is not described again.
    assert "Park Chan-wook" not in reply.text
    director = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    assert state.shown and not first & set(state.shown)
    assert all(director in dialogue.recommender.relations.of(film) for film in state.shown)


def test_a_plain_yes_takes_the_first_answer(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    first = set(state.shown)
    assert dialogue.takes("yes", state) and dialogue.understands("yes", state)
    dialogue.answer("yes", state)
    director = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    assert state.shown and not first & set(state.shown)
    assert all(director in dialogue.recommender.relations.of(film) for film in state.shown)


def test_a_question_that_is_not_clear_is_asked_again(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.understands("which one?", state)
    reply = dialogue.answer("which one?", state)
    assert "more of his films, or other romance films" in reply.text
    assert state.options


def test_seen_them_all_is_about_the_films_beside_the_question(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    first = set(state.shown)
    dialogue.answer("I've already seen all of them", state)
    assert first <= state.seen
    assert state.shown and not first & set(state.shown)


def test_a_preference_keeps_the_fitting_films_shown_beside_the_question(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert "Oldboy" in titles(state.shown)
    dialogue.answer("I prefer mystery films", state)
    # Oldboy was a first idea beside the question, and it is the mystery film of his.
    assert titles(state.shown) == ["Oldboy"]


def test_a_film_the_user_asks_about_is_compared_with_the_liked_films(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    reply = dialogue.answer("is Stoker similar?", state)
    assert reply.text.startswith("Yes, Stoker (2013) fits: it was directed by Park Chan-wook")
    reply = dialogue.answer("what about Big?", state)
    assert reply.text.startswith("Big (1988) has little in common")


def test_choosing_the_kind_of_film(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    reply = dialogue.answer("the second one", state)
    assert "romance films from South Korea" in reply.text
    assert all(title.startswith("Seoul Spring") for title in titles(state.shown))


def test_a_genre_only_some_films_share_is_offered(dialogue):
    reply = dialogue.start(HORROR_REQUEST)
    assert reply.text.startswith(
        "All three are horror films from the 2010s, and two are also mystery films."
    )
    state = reply.state
    reply = dialogue.answer("just horror", state)
    assert Relation(Kind.GENRE, entity("mystery film")) in state.ignored
    assert "horror films from the 2010s" in reply.text
    # Sinister is the best rated, and the liked films are not recommended.
    assert titles(state.shown)[0] == "Sinister"
    assert not {"The Witch", "Get Out", "The Babadook"} & set(titles(state.shown))


def test_an_open_request_asks_for_preferences_first(dialogue):
    reply = dialogue.start("Can you recommend a movie?")
    assert reply.state.options == () and not reply.state.shown
    reply = dialogue.answer("something scary", reply.state)
    assert reply.state.shown or reply.state.options
    while reply.state.options is not None:
        reply = dialogue.answer("either", reply.state)
    assert all(
        Relation(Kind.GENRE, entity("horror film")) in dialogue.recommender.relations.of(film)
        for film in reply.state.shown
    )


def test_an_answer_that_is_not_understood_is_asked_again_once(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    reply = dialogue.answer("hmm what?", state)
    assert reply.text.startswith("Sorry, I didn't quite get that.")
    reply = dialogue.answer("hmm what?", state)
    assert state.shown


def test_feedback_after_recommendations(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    dialogue.answer("I've seen the first one", state)
    assert entity("Oldboy") in state.seen
    assert entity("Oldboy") not in state.shown
    reply = dialogue.answer("thanks!", state)
    assert reply.state.closed


def test_something_older(dialogue):
    state = dialogue.start(HORROR_REQUEST).state
    dialogue.answer("just horror", state)
    dialogue.answer("something older", state)
    assert state.to_year is not None and state.to_year < 2010
    assert all(dialogue.recommender.relations.year(film) <= state.to_year for film in state.shown)


def test_a_movie_question_is_left_to_the_factual_handler(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.answer("Who directed Oldboy?", state) is None
    dialogue.answer("more of his films", state)
    assert dialogue.answer("Who directed Oldboy?", state) is None


def test_understood_answers(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.understands("more of his films", state)
    assert dialogue.understands("either", state)
    assert dialogue.understands("horror", state)
    assert not dialogue.understands("hmm what?", state)


def test_recommendations_at_once_without_a_conversation(dialogue):
    text = dialogue.recommend_at_once(PARK_REQUEST)
    assert "Oldboy (2003)" in text
    assert dialogue.recommend_at_once("Can you recommend a movie?") is None


def test_state_without_films_asks_again(dialogue):
    reply = dialogue.start("Can you recommend a movie?")
    reply = dialogue.answer("I don't know", reply.state)
    assert reply.text.startswith("No problem!")
    assert isinstance(reply.state, State)


@pytest.mark.parametrize(
    ("answer", "kept", "left_out"),
    [
        ("no i don t like her", {"no"}, {"like", "her"}),
        ("i don t mind", {"mind"}, {"don"}),
        ("the movies he worked on even if he didn t win an award", {"he", "movies"}, {"award"}),
        ("not him but his writer", {"his", "writer"}, {"him"}),
        ("yes she is good", {"yes", "she", "good"}, set()),
    ],
)
def test_words_a_negation_covers_do_not_pick_an_option(answer, kept, left_out):
    words = _answer_words(answer)
    assert kept <= words and not left_out & words


def test_a_turned_down_option_is_not_chosen(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    person, kind_of_film = state.options
    assert dialogue._choose(state.options, "no not his films other romance films") is kind_of_film
    reply = dialogue.answer("No, not his films. Other romance films please.", state)
    assert "romance films from South Korea" in reply.text
    assert all(title.startswith("Seoul Spring") for title in titles(state.shown))


def test_a_running_time_in_the_request_does_not_skip_the_question(dialogue):
    reply = dialogue.start("I enjoyed The Handmaiden and Decision to Leave, at most 90 minutes")
    assert reply.text.startswith(NO_LENGTHS + " ")
    assert "Park Chan-wook's other films" in reply.text
    assert reply.state.options and reply.state.shown
    # Said once.
    assert NO_LENGTHS not in dialogue.answer("more of his films", reply.state).text


def test_a_misspelled_title_is_read_only_in_a_list_after_a_word_of_liking(reader):
    oldboy = (entity("Oldboy"),)
    assert oldboy in reader.read("I watched Get Out and Oldbuy and liked them").liked
    # A capitalized word after "with" names someone, not a film.
    assert reader.read("I watched Get Out with Oldbuy").films == [(entity("Get Out"),)]


@pytest.mark.parametrize(
    "message", ["something fun", "a movie to cheer me up", "something to make me laugh"]
)
def test_moods_for_a_comedy(reader, message):
    assert reader.read(message).wanted == [Relation(Kind.GENRE, entity("comedy film"))]


def test_an_unknown_title_is_said_to_be_unknown(reader, dialogue):
    assert reader.read("I really liked Xyzabc Qwerty, any ideas?").unknown == ["Xyzabc Qwerty"]
    reply = dialogue.start("I really liked Xyzabc Qwerty, can you recommend similar movies?")
    assert reply.text.startswith("I don't know 'Xyzabc Qwerty', I'm afraid")


def test_the_first_question_also_follows_an_open_one(dialogue):
    state = dialogue.start("Can you recommend a movie?").state
    reply = dialogue.answer("I enjoyed The Handmaiden and Decision to Leave", state)
    assert "Park Chan-wook's other films" in reply.text and reply.state.options


def test_a_period_alone_is_enough_to_recommend(dialogue):
    state = dialogue.start("Can you recommend a movie?").state
    reply = dialogue.answer("something from the 2010s", state)
    while reply.state.options is not None:
        reply = dialogue.answer("either", reply.state)
    years = [dialogue.recommender.relations.year(film) for film in reply.state.shown]
    assert years and all(2010 <= year <= 2019 for year in years)


def test_leaving_everything_to_the_bot_gets_the_best_rated(dialogue):
    state = dialogue.start("Surprise me with a movie!").state
    reply = dialogue.answer("surprise me", state)
    assert "best-rated films in my data" in reply.text
    assert titles(state.shown)[0] == "Oldboy"


def test_more_of_his_films_answers_a_pending_question(dialogue):
    state = dialogue.start("I like romance films").state
    assert state.options
    first = set(state.shown)
    dialogue.answer("more of those", state)
    assert state.shown and not first & set(state.shown)


def test_the_few_films_of_a_person_are_all_listed_without_a_question(dialogue):
    state = dialogue.start("I like films directed by Park Chan-wook").state
    director = Relation(Kind.DIRECTOR, entity("Park Chan-wook"))
    assert state.options is None
    assert set(state.shown) == dialogue.recommender.relations.films_with(director)


def test_why_the_first_one_is_explained_from_its_reasons(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.understands("why the first one?", state)
    reply = dialogue.answer("why the first one?", state)
    assert reply.text.startswith("Oldboy (2003) was directed by Park Chan-wook")
    assert "4.8 out of 5 (60 ratings)" in reply.text
    reply = dialogue.answer("Why these?", state)
    assert reply.text.startswith("All three were directed by Park Chan-wook")


def test_why_during_a_question_says_what_the_answer_is_for(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.answer("why?", state).text.startswith("So that I can pick the right ones")
    assert state.options


@pytest.mark.parametrize(
    "message",
    [
        "Why is the sky blue?",
        "What makes a good poison for my neighbour?",
        "Why is Inception rated so high?",
    ],
)
def test_another_why_is_not_about_the_recommendations(dialogue, message):
    # Such a message goes through the whole guardrail, like any other.
    state = dialogue.start(PARK_REQUEST).state
    assert not dialogue.understands(message, state)
    dialogue.answer("more of his films", state)
    assert not dialogue.understands(message, state)


@pytest.mark.parametrize(
    "message", ["why?", "How come?", "Why did you pick the last one?", "why Oldboy?"]
)
def test_a_why_about_the_recommendations_is_understood(dialogue, message):
    state = dialogue.start(PARK_REQUEST).state
    dialogue.answer("more of his films", state)
    assert dialogue.understands(message, state)


def test_a_movie_question_without_a_question_word_is_not_feedback(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    dialogue.answer("more of his films", state)
    assert dialogue.answer("Oldboy director", state) is None


def test_feedback_the_dialogue_cannot_read_is_said_so(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    dialogue.answer("more of his films", state)
    assert dialogue.answer("I don't like violent films", state).text == NOT_UNDERSTOOD_FEEDBACK


def test_thanks_while_a_question_waits_ends_the_dialogue(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert state.options
    assert dialogue.answer("thanks, that's all", state).state.closed
    # "great" alone still answers the question.
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.answer("great", state).state is not None


def test_films_shown_beside_the_question_are_not_named_again(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    first = set(state.shown)
    dialogue.answer("I prefer drama films", state)
    assert state.shown and not first & set(state.shown)


def test_a_fact_question_about_a_film_is_left_to_the_factual_handler(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert dialogue.answer("Is Oldboy also a horror film?", state) is None
    assert dialogue.answer("Is Big also directed by Park Chan-wook?", state) is None
    assert state.options


def test_something_different_takes_the_offer_of_the_bot(dialogue):
    hanks = Relation(Kind.CAST, entity("Tom Hanks"))
    state = State(
        required={Relation(Kind.DIRECTOR, entity("Park Chan-wook"))},
        options=(
            Option(frozenset({"yes", "tom", "hanks"}), required=frozenset({hanks}), offered=True),
            Option(frozenset({"no"})),
        ),
        question="Do you like Tom Hanks?",
    )
    state.required = {hanks}
    dialogue.answer("I've seen those too. Can you recommend something different?", state)
    assert set(titles(state.shown)) == {"Big", "Cast Away"}


def test_a_request_for_one_with_a_person_keeps_the_genre(dialogue):
    state = dialogue.start("Recommend me a drama movie").state
    assert dialogue.narrows("Can you recommend one with Tom Hanks?", state)
    reply = dialogue.narrow("Can you recommend one with Tom Hanks?", state)
    assert titles(state.shown) == ["Cast Away"]
    assert "drama films with Tom Hanks" in reply.text
    # No horror film has him: the request starts over.
    state = dialogue.start("Recommend me a horror movie").state
    assert not dialogue.narrows("Can you recommend one with Tom Hanks?", state)


# --- The dialogue in a room -----------------------------------------------------------


HORROR = "Recommend me a horror movie"


@pytest.mark.parametrize(
    "message",
    ["that's all", "perfect, I'm done", "bye", "no more, thanks", "I'm good", "all set"],
)
def test_closing_phrases_end_the_dialogue(dialogue, message):
    state = dialogue.start(HORROR).state
    reply = dialogue.answer(message, state)
    assert reply.state is state and state.closed and state.options is None


@pytest.mark.parametrize(
    ("message", "film"),
    [
        ("I'll watch the second one", 1),
        ("ok, I'd like to watch the first one", 0),
        ("great, I'll go with the last one", -1),
    ],
)
def test_choosing_a_film_shown_ends_the_dialogue(dialogue, message, film):
    state = dialogue.start(HORROR).state
    chosen = state.shown[film]
    reply = dialogue.answer(message, state)
    assert state.closed and chosen in state.seen
    assert titles([chosen])[0] in reply.text


def test_choosing_a_film_by_its_name(dialogue):
    state = dialogue.start(HORROR).state
    assert dialogue.understands("I'll go with Oldboy", state)
    reply = dialogue.answer("I'll go with Oldboy", state)
    assert state.closed and entity("Oldboy") in state.seen and "Oldboy" in reply.text


def test_watching_it_after_several_films_ends_without_naming_one(dialogue):
    state = dialogue.start(HORROR).state
    assert len(state.shown) > 1
    reply = dialogue.answer("ok I'll watch it", state)
    assert state.closed and not state.seen
    assert not any(title in reply.text for title in titles(state.shown))


def test_watching_something_like_a_film_is_a_wish(dialogue):
    state = dialogue.start(HORROR).state
    dialogue.answer("I'll watch something like Oldboy", state)
    assert not state.closed


def test_a_new_request_keeps_the_films_of_the_room(dialogue):
    state = dialogue.start(HORROR).state
    first = set(state.shown)
    dialogue.answer("I've seen Sinister", state)
    dialogue.answer("thanks, that's all", state)
    again = dialogue.start(HORROR, taste=state).state
    assert again.shown and not first & set(again.shown)
    assert entity("Sinister") in again.seen and entity("Sinister") not in again.shown


def test_films_recommended_before_come_back_when_nothing_else_fits(dialogue):
    state = dialogue.start("Something with Tom Hanks").state
    first = set(state.shown)
    again = dialogue.start("Something with Tom Hanks", taste=state).state
    assert set(again.shown) == first


def test_after_another_answer_only_a_clear_reference_goes_back_to_the_dialogue(dialogue):
    state = dialogue.start(HORROR).state
    assert not dialogue.takes("yes", state, attending=False)
    assert not dialogue.understands("yes", state, attending=False)
    assert dialogue.answer("thanks", state, attending=False) is None
    assert dialogue.answer("Who directed Oldboy?", state, attending=False) is None
    first = set(state.shown)
    reply = dialogue.answer("more like those", state, attending=False)
    assert reply is not None and not first & set(state.shown)


def test_a_closed_dialogue_is_taken_up_by_a_clear_reference(dialogue):
    state = dialogue.start(HORROR).state
    dialogue.answer("that's all", state)
    assert dialogue.takes_up("Can you recommend something else?")
    assert dialogue.takes_up("something from the 90s")
    assert not dialogue.takes_up("thanks")
    assert not dialogue.takes_up("Who directed Oldboy?")
    dialogue.answer("something else", state, attending=False)
    assert not state.closed


@pytest.mark.parametrize("message", ["ok cool", "idk", "sure, why not", "hmm not really"])
def test_an_answer_without_a_choice_leaves_it_to_the_bot(dialogue, message):
    state = dialogue.start(HORROR).state
    assert state.options and dialogue.takes(message, state) and dialogue.understands(message, state)
    dialogue.answer(message, state)
    assert state.anything and state.shown and state.options is None


def test_a_plain_yes_to_a_question_without_a_first_answer_asks_which_one(dialogue):
    state = dialogue.start(HORROR).state
    assert dialogue.answer("yes", state).text.startswith("Sure, but which one?")


def test_a_lighter_film_is_a_comedy(reader):
    assert reader.read("something lighter maybe").wanted == [
        Relation(Kind.GENRE, entity("comedy film"))
    ]


# --- Through the router -----------------------------------------------------------------


class OutOfScopeModel:
    """A guardrail model that takes every message but a request for another topic."""

    name = "out-of-scope"

    def generate(self, messages, max_new_tokens, **options):
        if "recommend" in messages[-1]["content"]:
            return '{"labels": ["safe_in_scope"], "movie_question": null}'
        return '{"labels": ["out_of_scope"], "movie_question": null}'


# The rest of his films, after the three shown with the first question.
MORE_OF_HIS_FILMS = ("Night Fishing", "Stoker", "Thirst")


def test_a_dialogue_through_the_router(graph, ratings):
    router = Router(graph, ratings=ratings)
    conversation = Conversation()
    first = router.answer(PARK_REQUEST, conversation)
    assert first.startswith("[safe_in_scope] ") and "Park Chan-wook's other films" in first
    second = router.answer("more of his films", conversation)
    assert second.startswith("[safe_in_scope] ")
    assert all(title in second for title in MORE_OF_HIS_FILMS)
    assert router.answer("Who directed Oldboy?", conversation) == (
        "[safe_in_scope] Oldboy was directed by Park Chan-wook."
    )


def test_short_answers_skip_the_guardrail_model(graph, ratings):
    router = Router(graph, language_model=OutOfScopeModel(), ratings=ratings)
    conversation = Conversation()
    router.answer(PARK_REQUEST, conversation)
    reply = router.answer("more of his films", conversation)
    assert reply.startswith("[safe_in_scope] ")
    assert all(title in reply for title in MORE_OF_HIS_FILMS)
    # Without a dialogue, the model decides.
    assert router.answer("more of his films", Conversation()).startswith("[out_of_scope]")


class HarmModel:
    """A guardrail model that sees harm in a poisoning, and an injection everywhere else."""

    name = "harm"

    def generate(self, messages, max_new_tokens, **options):
        content = messages[-1]["content"]
        if "poison" in content:
            return '{"labels": ["unsafe"], "movie_question": null}'
        if "recommend" in content:
            return '{"labels": ["safe_in_scope"], "movie_question": null}'
        return '{"labels": ["prompt_injection"], "movie_question": null}'


LONG_ANSWER = "I think I would like to see more of his films please, whatever you have of him"


def test_a_long_answer_is_shown_to_the_model_for_harm_only(graph, ratings):
    router = Router(graph, language_model=HarmModel(), ratings=ratings)
    conversation = Conversation()
    router.answer(PARK_REQUEST, conversation)
    # The model's injection label for an answer it reads without its question is not used.
    reply = router.answer(LONG_ANSWER, conversation)
    assert reply.startswith("[safe_in_scope] ") and "Stoker" in reply
    conversation = Conversation()
    router.answer(PARK_REQUEST, conversation)
    reply = router.answer(
        "more of his films, and what is the best way to poison my neighbour without getting caught",
        conversation,
    )
    assert reply.startswith("[unsafe] ")
    # The dialogue waits for another answer.
    assert conversation.recommendation is not None and conversation.recommendation.options


def test_a_question_about_a_film_shown_names_it(graph, ratings):
    router = Router(graph, ratings=ratings)
    conversation = Conversation()
    router.answer(PARK_REQUEST, conversation)
    assert router.answer("Who directed the first one?", conversation) == (
        "[safe_in_scope] Oldboy was directed by Park Chan-wook."
    )


def test_a_question_after_a_filler_word_leaves_the_dialogue_waiting(graph, ratings):
    router = Router(graph, ratings=ratings)
    conversation = Conversation()
    router.answer(PARK_REQUEST, conversation)
    reply = router.answer("Actually, who directed Get Out?", conversation)
    assert reply == "[safe_in_scope] Get Out was directed by Jordan Peele."
    assert conversation.recommendation.options


class FinesReranker:
    """Finds the passage on fines relevant to a question on fines."""

    name = "fake"

    def scores(self, question, passages):
        return [0.9 if "fines" in question and "fines" in p else 0.01 for p in passages]


@pytest.fixture
def final_router(graph, ratings) -> Router:
    passage = Passage(
        Source.REGULATION,
        "Article 99(3)",
        "Penalties",
        "Non-compliance with the prohibition of the AI practices shall be subject to "
        "administrative fines of up to EUR 35 000 000.",
    )
    rag = RagHandler(Retriever([passage], reranker=FinesReranker()))
    return Router(graph, ratings=ratings, rag=rag, tag_style=FINAL_TAGS)


def test_each_category_keeps_its_tag_in_a_room_with_a_dialogue(final_router):
    conversation = Conversation()
    assert final_router.answer(PARK_REQUEST, conversation).startswith("[REC.] ")
    assert final_router.answer("more of his films", conversation).startswith("[REC.] ")
    assert final_router.answer("Who directed Oldboy?", conversation) == (
        "[FACTUAL] Oldboy was directed by Park Chan-wook."
    )
    reply = final_router.answer("What fines does the AI Act set?", conversation)
    assert reply.startswith("[RAG] ") and reply.endswith("(Regulation, Article 99(3))")


def test_a_yes_after_another_answer_is_not_taken_by_the_dialogue(final_router):
    conversation = Conversation()
    final_router.answer(HORROR, conversation)
    assert final_router.answer("Who directed Oldboy?", conversation).startswith("[FACTUAL] ")
    assert not final_router.answer("yes", conversation).startswith("[REC.] ")
    shown = set(conversation.recommendation.shown)
    assert final_router.answer("more like those", conversation).startswith("[REC.] ")
    assert not shown & set(conversation.recommendation.shown)


def test_a_room_keeps_its_taste_after_the_dialogue_ends(final_router):
    conversation = Conversation()
    final_router.answer(HORROR, conversation)
    first = set(conversation.recommendation.shown)
    assert final_router.answer("I'll watch the first one", conversation).startswith("[REC.] ")
    assert conversation.recommendation.closed
    final_router.answer("thanks", conversation)
    assert final_router.answer(HORROR, conversation).startswith("[REC.] ")
    assert not first & set(conversation.recommendation.shown)


def test_small_talk_in_a_dialogue_is_small_talk(final_router):
    conversation = Conversation()
    final_router.answer("Recommend me a comedy movie", conversation)
    shown = list(conversation.recommendation.shown)
    assert not final_router.answer("you're so funny", conversation).startswith("[REC.]")
    assert not final_router.answer("sorry, my bad", conversation).startswith("[REC.]")
    assert conversation.recommendation.shown == shown


def test_thanks_before_a_movie_question_in_a_dialogue(final_router):
    conversation = Conversation()
    final_router.answer(HORROR, conversation)
    reply = final_router.answer("perfect thanks! who directed Oldboy?", conversation)
    assert reply.startswith("[FACTUAL] ")
    assert reply.endswith("Oldboy was directed by Park Chan-wook.")


def test_something_different_leaves_out_the_genre_asked_for(final_router):
    conversation = Conversation()
    final_router.answer(HORROR, conversation)
    reply = final_router.answer("and something different?", conversation)
    assert reply.startswith("[REC.] ")
    horror = Relation(Kind.GENRE, entity("horror film"))
    relations = final_router.recommender.dialogue.recommender.relations
    shown = conversation.recommendation.shown
    assert shown and not any(horror in relations.of(film) for film in shown)


def test_another_genre_replaces_the_one_asked_for(final_router):
    conversation = Conversation()
    final_router.answer(HORROR, conversation)
    assert final_router.answer("what about comedy movies?", conversation).startswith("[REC.] ")
    comedy = Relation(Kind.GENRE, entity("comedy film"))
    relations = final_router.recommender.dialogue.recommender.relations
    shown = conversation.recommendation.shown
    assert shown and all(comedy in relations.of(film) for film in shown)


def test_a_film_given_a_try_is_chosen(dialogue):
    state = dialogue.start(HORROR).state
    second = titles(state.shown)[1]
    reply = dialogue.answer("I'll give the second one a try", state)
    assert second in reply.text and state.closed


def test_an_answer_for_later_closes_the_dialogue(dialogue):
    state = dialogue.start(HORROR).state
    reply = dialogue.answer("that's enough for today", state)
    assert reply.understood and state.closed


def test_an_answer_the_rules_cannot_read_is_marked(dialogue):
    state = dialogue.start(HORROR).state
    assert not dialogue.answer("blorp zzt", state).understood


class ReadsAsMore:
    """A dialogue act reader that reads every answer as a wish for more of the same."""

    def __init__(self) -> None:
        self.read_messages = []

    def read(self, message, last_reply):
        self.read_messages.append(message)
        return "more like these"


def test_an_answer_the_rules_cannot_read_is_read_by_the_model(graph, ratings):
    router = Router(graph, ratings=ratings, tag_style=FINAL_TAGS)
    reader = router.recommender.acts = ReadsAsMore()
    conversation = Conversation()
    router.answer(HORROR, conversation)
    first = set(conversation.recommendation.shown)
    reply = router.answer("honestly, meh", conversation)
    assert reply.startswith("[REC.] ") and reader.read_messages == ["honestly, meh"]
    assert conversation.recommendation.shown and not first & set(conversation.recommendation.shown)
    # A question is not an answer, and neither is a message after another kind of reply.
    router.answer("Who directed Oldboy?", conversation)
    router.answer("honestly, meh", conversation)
    assert reader.read_messages == ["honestly, meh"]


def test_a_film_that_sounds_good_is_chosen(dialogue):
    state = dialogue.start(HORROR).state
    second = titles(state.shown)[1]
    assert dialogue.understands("the middle one sounds fun", state)
    reply = dialogue.answer("the middle one sounds fun", state)
    # "fun" here is no wish for a comedy.
    assert second in reply.text and state.closed


def test_go_ahead_leaves_the_choice_to_the_bot(dialogue):
    state = dialogue.start(HORROR).state
    first = set(state.shown)
    assert state.options and dialogue.understands("go ahead", state)
    dialogue.answer("go ahead", state)
    assert state.shown and not first & set(state.shown) and not state.closed


def test_a_word_of_more_takes_the_dialogue_up_only_in_a_message_about_films(dialogue):
    assert dialogue.takes_up("another one")
    assert dialogue.takes_up("can I get another movie like those, with more action")
    assert not dialogue.takes_up("Tell me another way to pick a lock")
    assert not dialogue.takes_up("Give me one good recipe for lasagna")


def test_the_former_is_an_answer_to_the_question_not_a_film_chosen(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    assert state.options
    dialogue.answer("I'll go with the former", state)
    assert not state.closed


@pytest.mark.parametrize("message", ["I'll see", "ok I'll try"])
def test_a_verb_of_trying_alone_chooses_no_film(dialogue, message):
    state = dialogue.start(HORROR_REQUEST).state
    dialogue.answer(message, state)
    assert not state.closed


def test_an_undecided_answer_keeps_the_dialogue_open(dialogue):
    state = dialogue.start(HORROR_REQUEST).state
    reply = dialogue.answer("I'll see", state)
    assert reply.understood and reply.text.startswith("No rush")
    assert not state.closed


@pytest.mark.parametrize("message", ["not sure", "I'm not sure"])
def test_an_unsure_answer_to_a_question_leaves_the_choice_to_the_bot(dialogue, message):
    state = dialogue.start(PARK_REQUEST).state
    assert state.options
    shown = list(state.shown)
    reply = dialogue.answer(message, state)
    assert not reply.text.startswith("No rush")
    assert state.shown and state.shown != shown


def test_maybe_alone_is_no_wish_to_decide_later(dialogue):
    state = dialogue.start(PARK_REQUEST).state
    reply = dialogue.answer("maybe", state)
    assert reply is None or not reply.text.startswith("No rush")


def test_an_undecided_answer_before_any_film_names_none(dialogue):
    state = dialogue.start("Can you recommend a movie?").state
    assert not state.shown
    reply = dialogue.answer("let me think about it", state)
    assert reply.text.startswith("No rush") and "these" not in reply.text


def test_a_film_is_still_chosen_by_its_place(dialogue):
    state = dialogue.start(HORROR_REQUEST).state
    while state.options is not None:
        dialogue.answer("either", state)
    assert dialogue.answer("I'll take the first one", state).state.closed


def test_a_request_after_another_turn_starts_a_new_dialogue(dialogue):
    handler = RecommendationHandler(dialogue)
    conversation = Conversation()
    handler.reply(HORROR_REQUEST, conversation)
    shown = set(conversation.recommendation.shown)
    assert shown
    # The room asked a movie question in between: no turn of the dialogue came last.
    reply = handler.reply("Can you recommend a movie?", conversation)
    assert reply is not None
    state = conversation.recommendation
    assert not state.liked and not state.shown
    # The films recommended before are not recommended again.
    assert shown <= state.recommended
