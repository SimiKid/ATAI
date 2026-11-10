import pytest
from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex, tokenize
from atai_agent.nlu.question import (
    BOX_OFFICE,
    PUBLICATION_DATE,
    RATING,
    Approach,
    EntityNotFound,
    Filter,
    Ordering,
    QuestionParser,
    RelationNotFound,
    Target,
    ValueCondition,
    YearCondition,
    detect_ordering,
    find_ordering,
    find_thresholds,
    find_year,
    negation_positions,
    split_approach,
)

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"


@pytest.fixture(scope="module")
def parser(qa_graph) -> QuestionParser:
    return QuestionParser(qa_graph, LabelIndex(qa_graph))


@pytest.mark.parametrize(
    ("message", "approach", "question"),
    [
        (
            "Please answer this question with a factual approach: Who directed 'Arrival'?",
            Approach.FACTUAL,
            "Who directed 'Arrival'?",
        ),
        (
            "Please answer this question with an embedding approach: Who directed 'Arrival'?",
            Approach.EMBEDDINGS,
            "Who directed 'Arrival'?",
        ),
        (
            "Please answer this question: Who directed 'Arrival'?",
            Approach.ANY,
            "Who directed 'Arrival'?",
        ),
        ("Who directed 'Arrival'?", Approach.ANY, "Who directed 'Arrival'?"),
        # Chat around the question is dropped, the question itself is kept whole.
        (
            "hi, quick question: who directed 'Arrival'? thanks!",
            Approach.ANY,
            "who directed 'Arrival'?",
        ),
        (
            "Hello! Could you tell me who directed Arrival? Thank you",
            Approach.ANY,
            "who directed Arrival?",
        ),
        ("Who directed Arrival please", Approach.ANY, "Who directed Arrival"),
        (
            "Hey there, when did Thank You for Smoking come out?",
            Approach.ANY,
            "when did Thank You for Smoking come out?",
        ),
        ("Interstellar: who directed it?", Approach.ANY, "Interstellar: who directed it?"),
        # Only whole words are chat: the end of "Gravity" is not "ty", and a title may
        # start with a word that is also an apology.
        ("Who directed Gravity", Approach.ANY, "Who directed Gravity"),
        ("Who directed Gravity.", Approach.ANY, "Who directed Gravity"),
        ("Who directed Arrival ty", Approach.ANY, "Who directed Arrival"),
        (
            "Sorry to Bother You: who directed it?",
            Approach.ANY,
            "Sorry to Bother You: who directed it?",
        ),
        ("Sorry, who directed Arrival?", Approach.ANY, "who directed Arrival?"),
        # Thanks for an earlier answer come before the next question, but a title may
        # start with "Thank You" or "Now".
        (
            "Thanks for the help! Now, who directed Arrival?",
            Approach.ANY,
            "who directed Arrival?",
        ),
        ("Ok, thanks a lot! Who directed Arrival?", Approach.ANY, "Who directed Arrival?"),
        (
            "Thank You for Smoking: who directed it?",
            Approach.ANY,
            "Thank You for Smoking: who directed it?",
        ),
        ("Now You See Me: who directed it?", Approach.ANY, "Now You See Me: who directed it?"),
        (
            "Questionable Ethics: who directed it?",
            Approach.ANY,
            "Questionable Ethics: who directed it?",
        ),
    ],
)
def test_split_approach(message, approach, question):
    assert split_approach(message) == (approach, question)


def test_chat_around_the_question_does_not_change_the_reading(parser):
    parsed = parser.parse("hi, quick question: who directed Manchester by the Sea? thanks!")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q600"), URIRef(WDT + "P57"))
    assert parsed.filters == ()


def test_name_before_a_colon_is_the_subject(parser):
    parsed = parser.parse("Manchester by the Sea: who directed it?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q600"), URIRef(WDT + "P57"))


@pytest.mark.parametrize(
    ("question", "ordering"),
    [
        ("which movie has the earliest release date", Ordering(PUBLICATION_DATE, False)),
        ("which film came out most recently", Ordering(PUBLICATION_DATE, True)),
        ("which movie by sofia coppola is the highest rated", Ordering(RATING, True, True)),
        ("what is the lowest rated film of sofia coppola", Ordering(RATING, False, True)),
        ("which film grossed the most", Ordering(BOX_OFFICE, True, True)),
        ("which film made the least money", Ordering(BOX_OFFICE, False, True)),
        ("which sofia coppola film is rated the highest", Ordering(RATING, True, True)),
        ("which is the highest grossing film by sofia coppola", Ordering(BOX_OFFICE, True, True)),
        ("which film has the highest user rating", Ordering(RATING, True, True)),
        ("which is the lowest user rated film", Ordering(RATING, False, True)),
        ("who was the first actor", None),
        ("who directed arrival", None),
    ],
)
def test_detect_ordering(question, ordering):
    assert detect_ordering(question.split()) == ordering


@pytest.mark.parametrize(
    ("message", "entity", "predicate", "target"),
    [
        (
            "Please answer this question with a factual approach: "
            "Who wrote the screenplay for 'The Handmaiden'?",
            "Q200",
            "P58",
            Target.TAIL,
        ),
        (
            "Please answer this question with a factual approach: "
            "What are the countries of origin of 'Interstellar'?",
            "Q400",
            "P495",
            Target.TAIL,
        ),
        (
            "Please answer this question with a factual approach: "
            "When did the movie 'Manchester by the Sea' come out?",
            "Q600",
            "P577",
            Target.TAIL,
        ),
        (
            "Please answer this question: Who is the composer of 'The Father'?",
            "Q100",
            "P86",
            Target.TAIL,
        ),
        ("Which movies did Sofia Coppola direct?", "Q300", "P57", Target.HEAD),
        ("How many movies has 'Céline Sciamma' directed?", "Q800", "P57", Target.HEAD),
        ("Who directed 'The Cat o' Nine Tails'?", "Q700", "P57", Target.TAIL),
        ("What is the MPA film rating of Interstellar?", "Q400", "P1657", Target.TAIL),
    ],
)
def test_course_style_questions(parser, message, entity, predicate, target):
    parsed = parser.parse(message)
    assert (parsed.entity, parsed.predicate, parsed.target) == (
        URIRef(WD + entity),
        URIRef(WDT + predicate),
        target,
    )
    assert parsed.in_graph


def test_title_containing_a_relation_word_is_not_split(parser):
    # "father" is a relation and "composer" an entity; only the film has a composer.
    parsed = parser.parse("Who is the composer of The Father?")
    assert (parsed.mention, parsed.entity, parsed.predicate) == (
        "The Father",
        URIRef(WD + "Q100"),
        URIRef(WDT + "P86"),
    )


def test_relation_choice_depends_on_the_entity(parser):
    assert parser.parse("Which country is Sofia Coppola from?").predicate == URIRef(WDT + "P27")
    assert parser.parse("Which country is Interstellar from?").predicate == URIRef(WDT + "P495")


def test_superlative_keeps_the_selecting_relation(parser):
    parsed = parser.parse(
        "Please answer this question with a factual approach: "
        "Which movie directed by 'Sofia Coppola' has the earliest release date?"
    )
    assert (parsed.entity, parsed.predicate, parsed.target) == (
        URIRef(WD + "Q300"),
        URIRef(WDT + "P57"),
        Target.HEAD,
    )
    assert parsed.ordering == Ordering(PUBLICATION_DATE, descending=False)


def test_misspelled_title_is_found_by_fuzzy_matching(parser):
    parsed = parser.parse("When did manchester by the see come out?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q600"), URIRef(WDT + "P577"))


def test_relation_words_are_not_read_as_a_title(parser):
    # "The Director" is a film with a cast, and "star" is a phrase for cast member, but
    # "star" is part of the name "Star Wars" and "the director" asks for the relation.
    parsed = parser.parse("who is the director of star wars")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q500"), URIRef(WDT + "P57"))


def test_title_without_its_episode_number_is_found(parser):
    parsed = parser.parse("who is the director of Star Wars a new hope?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q950"), URIRef(WDT + "P57"))


def test_misspelled_title_beats_a_shorter_title_it_contains(parser):
    # "Blade" is a film with a composer too, but it leaves "Runnner" unexplained.
    parsed = parser.parse("Who is the composer of Blade Runnner?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q980"), URIRef(WDT + "P86"))


def test_misspelled_title_may_contain_a_relation_word(parser):
    # "act" is a phrasing of cast member, but here it belongs to the title.
    parsed = parser.parse("Who directed Sistr Act?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q990"), URIRef(WDT + "P57"))


def test_quoted_name_is_the_only_candidate(parser):
    parsed = parser.parse("Who directed 'Interstellar' in Manchester?")
    assert parsed.entity == URIRef(WD + "Q400")


def test_unconfirmed_pair_is_still_returned_for_the_embeddings(parser):
    parsed = parser.parse("Who directed Star Wars?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q500"), URIRef(WDT + "P57"))
    assert not parsed.in_graph


@pytest.mark.parametrize("message", ["Who is the composer?", "Who directed?", ""])
def test_question_without_entity(parser, message):
    with pytest.raises(EntityNotFound):
        parser.parse(message)


def test_question_without_relation(parser):
    with pytest.raises(RelationNotFound):
        parser.parse("What do you think of 'Interstellar'?")


@pytest.mark.parametrize(
    ("question", "count"),
    [
        ("How many movies did Sofia Coppola direct?", True),
        ("What is the number of films directed by Sofia Coppola?", True),
        ("Which movies did Sofia Coppola direct?", False),
    ],
)
def test_counting_questions_are_flagged(parser, question, count):
    parsed = parser.parse(question)
    assert parsed.count is count
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q300"), URIRef(WDT + "P57"))


@pytest.mark.parametrize(
    ("question", "filters"),
    [
        (
            "Which movies by Sofia Coppola are not in Japanese?",
            (Filter((), (URIRef(WD + "Q5287"),), negated=True),),
        ),
        (
            "Which movies directed by Sofia Coppola are in Japanese?",
            (Filter((), (URIRef(WD + "Q5287"),), negated=False),),
        ),
        (
            "Which films by Sofia Coppola star Bill Murray?",
            (Filter((URIRef(WDT + "P161"),), (URIRef(WD + "Q312"),), negated=False),),
        ),
        (
            "Which actors of 'Lost in Translation' didn't win an award?",
            (Filter((URIRef(WDT + "P166"),), (), negated=True),),
        ),
        ("Which movies did Sofia Coppola direct?", ()),
    ],
)
def test_further_names_and_relations_become_filters(parser, question, filters):
    parsed = parser.parse(question)
    assert parsed.entity == URIRef(WD + "Q300") or parsed.mention == "Lost in Translation"
    assert parsed.filters == filters


def test_leftover_relation_pairs_with_the_name_next_to_it(parser):
    # Sofia Coppola acted too, but "star" belongs to Bill Murray, so "films by" is
    # the relation asked for.
    parsed = parser.parse("Which films by Sofia Coppola star Bill Murray?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q300"), URIRef(WDT + "P57"))
    assert parsed.filters == (Filter((URIRef(WDT + "P161"),), (URIRef(WD + "Q312"),), False),)


def test_fuzzy_correction_must_respell_the_main_name(parser):
    # "romanc" resembles the film "Romance", but Dario Argento is the name asked about.
    parsed = parser.parse("Which films directed by Dario Argento are not romanc?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q701"), URIRef(WDT + "P57"))


def test_superlative_alone_implies_the_films_a_person_made(parser):
    parsed = parser.parse("Which Dario Argento movie was released first?")
    assert (parsed.entity, parsed.predicate, parsed.target) == (
        URIRef(WD + "Q701"),
        URIRef(WDT + "P57"),
        Target.HEAD,
    )
    assert parsed.ordering == Ordering(PUBLICATION_DATE, descending=False)
    assert parsed.filters == ()


@pytest.mark.parametrize(
    ("words", "exclude", "ordering"),
    [
        ("when was the last emperor released", {2, 3, 4}, None),
        ("which film came out later than 2010", {4, 5, 6}, None),
        # "first" belongs to the title "First Man"; "later" is the ordering asked for.
        ("which came out later first man or deep red", {4, 5}, Ordering(PUBLICATION_DATE, True)),
        ("which film came out last", set(), Ordering(PUBLICATION_DATE, True)),
    ],
)
def test_ordering_ignores_excluded_words(words, exclude, ordering):
    assert find_ordering(words.split(), exclude)[0] == ordering


def test_superlative_inside_a_title_is_not_an_ordering(parser):
    parsed = parser.parse("When did the movie The Last Emperor come out?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q1300"), URIRef(WDT + "P577"))
    assert parsed.ordering is None


def test_comparative_of_a_year_is_not_an_ordering(parser):
    parsed = parser.parse("Which films by Dario Argento came out later than 1972?")
    assert parsed.year == YearCondition(1972, ">")
    assert parsed.ordering is None


@pytest.mark.parametrize(
    ("words", "year", "positions"),
    [
        ("which movies came out in 2016", YearCondition(2016, "="), {5}),
        ("which films were released after 2010", YearCondition(2010, ">"), {4, 5}),
        ("which films came out before 2000", YearCondition(2000, "<"), {4, 5}),
        ("which film came out later than 2010", YearCondition(2010, ">"), {4, 5, 6}),
        ("who directed the 2017 dunkirk", YearCondition(2017, "="), {3}),
        ("who directed blade runner 2049", None, set()),
        (
            "which films came out between 2000 and 2010",
            YearCondition(2000, "range", 2010),
            {4, 5, 6, 7},
        ),
        (
            "which films came out from 2001 to 2010",
            YearCondition(2001, "range", 2010),
            {4, 5, 6, 7},
        ),
        # "2000-2010": the tokenizer drops the hyphen.
        ("which films came out 2000 2010", YearCondition(2000, "range", 2010), {4, 5}),
        (
            "films released after 2000 and before 2010",
            YearCondition(2001, "range", 2009),
            {2, 3, 5, 6},
        ),
        ("which films came out in the 1990s", YearCondition(1990, "range", 1999), {6}),
        ("which films came out in the 90s", YearCondition(1990, "range", 1999), {6}),
        ("which films came out in the 2000s", YearCondition(2000, "range", 2009), {6}),
        # Without "between", "and" may join two separate years.
        ("which films came out in 2000 and 2010", YearCondition(2000, "="), {5}),
        ("who directed up from 2009", YearCondition(2009, "="), {4}),
    ],
)
def test_find_year(words, year, positions):
    assert find_year(words.split(), set()) == (year, positions)


@pytest.mark.parametrize(
    "question",
    [
        "Who directed 2012?",
        "Who directed the movie 2012?",
        "Who is the director of the film '2012'?",
        "How many actors are in the film 2012?",
    ],
)
def test_year_that_names_the_film_is_not_a_condition(parser, question):
    parsed = parser.parse(question)
    assert (parsed.entity, parsed.year) == (URIRef(WD + "Q1200"), None)


def test_year_alone_selects_films(parser):
    parsed = parser.parse("Which movies came out in 1971?")
    assert (parsed.entity, parsed.predicate, parsed.target) == (
        None,
        PUBLICATION_DATE,
        Target.HEAD,
    )
    assert parsed.year == YearCondition(1971, "=")


@pytest.mark.parametrize(
    "question",
    [
        "Which Nolan films came out after 2010?",
        "which nolan films came out after 2010",
        "Which movies did Nolan direct after 2010?",
    ],
)
def test_family_name_alone_names_the_person(parser, question):
    parsed = parser.parse(question)
    assert (parsed.entity, parsed.predicate, parsed.target) == (
        URIRef(WD + "Q1400"),
        URIRef(WDT + "P57"),
        Target.HEAD,
    )
    assert parsed.year == YearCondition(2010, ">")


def test_unknown_name_does_not_leave_the_year_alone(parser):
    # Listing every film released after 2010 would silently ignore "Xyzzy".
    with pytest.raises(EntityNotFound):
        parser.parse("Which Xyzzy films came out after 2010?")


@pytest.mark.parametrize(
    ("text", "condition"),
    [
        ("which movies have a rating above 8", ValueCondition(RATING, ">", 8.0)),
        ("which movies are rated over 9.5", ValueCondition(RATING, ">", 9.5)),
        ("which films have a user rating of at least 9.9", ValueCondition(RATING, ">=", 9.9)),
        ("which films have a rating under 6,5", ValueCondition(RATING, "<", 6.5)),
        ("which films have a rating of 9 or more", ValueCondition(RATING, ">=", 9.0)),
        ("which films have a lower rating than 5", ValueCondition(RATING, "<", 5.0)),
        ("films rated at most 4", ValueCondition(RATING, "<=", 4.0)),
        # A negation before the bound, or inside it, reverses it.
        ("which movies did not have a user rating below 9.9", ValueCondition(RATING, ">=", 9.9)),
        ("films whose rating is not above 7", ValueCondition(RATING, "<=", 7.0)),
        ("films whose rating isn't above 7", ValueCondition(RATING, "<=", 7.0)),
        ("films without a rating below 8", ValueCondition(RATING, ">=", 8.0)),
    ],
)
def test_find_thresholds(text, condition):
    tokens = tokenize(text)
    words = [token.text for token in tokens]
    conditions, _, _ = find_thresholds(text, tokens, negation_positions(words), set())
    assert conditions == [condition]


def released(comparison: str, day: str) -> ValueCondition:
    return ValueCondition(PUBLICATION_DATE, comparison, day)


@pytest.mark.parametrize(
    ("text", "conditions"),
    [
        # Evaluation 2, question 14: the day counts, not only the year.
        ("which movies were released after 2027-03-01", [released(">", "2027-03-01")]),
        ("movies released on or after March 1, 2027", [released(">=", "2027-03-01")]),
        ("movies released before the 1st of March 2027", [released("<", "2027-03-01")]),
        ("movies released prior to mar. 1st, 2027", [released("<", "2027-03-01")]),
        ("movies released on 01.03.2027", [released("=", "2027-03-01")]),
        ("movies that came out 2027/3/1", [released("=", "2027-03-01")]),
        (
            "movies released between 2027-03-01 and 2027-12-31",
            [released(">=", "2027-03-01"), released("<=", "2027-12-31")],
        ),
        (
            "movies released from 1 March 2027 until 2 April 2027",
            [released(">=", "2027-03-01"), released("<=", "2027-04-02")],
        ),
        ("movies not released before 2027-03-01", [released(">=", "2027-03-01")]),
        # Not a date: the year alone is left to the year condition.
        ("movies released after 2027-02-30", []),
    ],
)
def test_find_thresholds_on_dates(text, conditions):
    tokens = tokenize(text)
    words = [token.text for token in tokens]
    found, _, _ = find_thresholds(text, tokens, negation_positions(words), set())
    assert found == conditions


def test_a_full_date_is_not_read_as_a_year(parser):
    parsed = parser.parse("Which movies were released after 2027-03-01?")
    assert (parsed.entity, parsed.predicate, parsed.year) == (None, PUBLICATION_DATE, None)
    assert parsed.thresholds == (released(">", "2027-03-01"),)


@pytest.mark.parametrize(
    "text", ["who directed the film 9", "what is the rating of 9", "which films did not win"]
)
def test_no_threshold_without_a_bound(text):
    tokens = tokenize(text)
    assert find_thresholds(text, tokens, set(), set()) == ([], set(), set())


def test_a_bound_alone_selects_films(parser):
    parsed = parser.parse("Which movies did not have a user rating below 9.9?")
    assert (parsed.entity, parsed.predicate, parsed.target) == (None, RATING, Target.HEAD)
    assert parsed.thresholds == (ValueCondition(RATING, ">=", 9.9),)


def test_the_negation_of_a_bound_is_not_a_filter(parser):
    parsed = parser.parse("Which films by Sofia Coppola do not have a rating below 8?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q300"), URIRef(WDT + "P57"))
    assert parsed.thresholds == (ValueCondition(RATING, ">=", 8.0),)
    assert parsed.filters == ()


def test_misspelled_title_beats_a_family_name(parser):
    # "Mullan" is Peter Mullan's family name, but the graph confirms the film "Mulan".
    assert parser.parse("Who directed Mullan?").entity == URIRef(WD + "Q1409")


def test_confirmed_family_name_is_not_respelled(parser):
    # "did Spielberg" resembles "David Spielberg", who directed a film too.
    parsed = parser.parse("Which movies did Spielberg direct?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q1404"), URIRef(WDT + "P57"))


def test_second_question_about_the_same_name_is_a_followup(parser):
    parsed = parser.parse("Who directed Lost in Translation and when was it released?")
    assert (parsed.entity, parsed.predicate) == (URIRef(WD + "Q311"), URIRef(WDT + "P57"))
    assert [(q.entity, q.predicate) for q in parsed.followups] == [
        (URIRef(WD + "Q311"), URIRef(WDT + "P577"))
    ]


def test_a_relation_said_twice_is_asked_once(parser):
    parsed = parser.parse("Who directed Jaws and who composed its music?")
    assert [(q.entity, q.predicate) for q in parsed.followups] == [
        (URIRef(WD + "Q1405"), URIRef(WDT + "P86"))
    ]


def test_followups_keep_the_order_of_the_message(parser):
    parsed = parser.parse("When was Lost in Translation released and who directed it?")
    assert parsed.predicate == URIRef(WDT + "P577")
    assert [q.predicate for q in parsed.followups] == [URIRef(WDT + "P57")]


@pytest.mark.parametrize(
    "question",
    [
        # No "and" plus question word between the phrases.
        "Who directed and wrote The Handmaiden?",
        # A second name makes the phrase a condition, not a question.
        "Which films by Sofia Coppola star Bill Murray?",
        # The same relation said twice is one question.
        "Who composed the music for The Father and who scored it?",
    ],
)
def test_no_followup_without_a_joined_question(parser, question):
    assert parser.parse(question).followups == ()


def test_the_main_name_is_not_a_filter(parser):
    parsed = parser.parse("Who directed Manchester by the Sea?")
    assert parsed.mention == "Manchester by the Sea"
    assert parsed.filters == ()


@pytest.mark.parametrize(
    ("question", "predicate"),
    [
        # Dario Argento directed his films; Tom Hanks acted in far more than he directed.
        ("Which Dario Argento movies are crime films?", "P57"),
        ("Which Tom Hanks movies came out after 1980?", "P161"),
    ],
)
def test_a_name_before_movies_takes_the_main_role_of_the_person(parser, question, predicate):
    parsed = parser.parse(question)
    assert (parsed.predicate, parsed.target) == (URIRef(WDT + predicate), Target.HEAD)


def test_movies_only_names_who_made_them_after_the_name_before_it(parser):
    # "film" follows the title "They" here; it says nothing about "A New Hope", which
    # has a director although it is not typed as a film.
    parsed = parser.parse("Where did they film A New Hope?")
    assert not (parsed.entity == URIRef(WD + "Q960") and parsed.in_graph)
