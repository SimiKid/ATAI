import pytest
from rdflib import URIRef

from atai_agent.kg.labels import LabelIndex, normalize
from atai_agent.nlu.relations import RelationDetector

WDT = "http://www.wikidata.org/prop/direct/"


@pytest.fixture(scope="module")
def detector(qa_graph) -> RelationDetector:
    return RelationDetector(LabelIndex(qa_graph))


def first_predicates(detector: RelationDetector, question: str) -> tuple[str, ...]:
    matches = detector.find(normalize(question).split())
    return tuple(predicate.removeprefix(WDT) for predicate in matches[0].predicates)


@pytest.mark.parametrize(
    ("question", "predicates"),
    [
        ("Who wrote the screenplay for 'The Handmaiden'?", ("P58",)),
        ("What are the countries of origin of 'Interstellar'?", ("P495",)),
        ("When did the movie 'Manchester by the Sea' come out?", ("P577",)),
        ("Which awards did the movie 'There Will Be Blood' receive?", ("P166",)),
        ("What is the original language of the movie 'Capernaum'?", ("P364",)),
        ("Who is the composer of 'The Father'?", ("P86",)),
        ("Who is the director of photography of 'Blade Runner 2049'?", ("P344",)),
        ("Which country is 'Bong Joon-ho' from?", ("P495", "P27", "P17")),
        ("Where was 'Christopher Nolan' born?", ("P19",)),
        ("When was 'Christopher Nolan' born?", ("P569",)),
        ("What user tags does 'Ex Machina' have?", ("http://ddis.ch/atai/tag",)),
        ("Who helmed 'Moonstruck'?", ("P57",)),
        ("In which films did 'Madison Smith' act?", ("P161",)),
        ("Where is 'The Grand Budapest Hotel' set?", ("P840",)),
        ("How much money did 'Die Hard' make?", ("P2142",)),
        ("Which company distributed 'Swing Shift'?", ("P750",)),
        ("Where was 'Barney's Version' produced?", ("P495", "P27")),
        ("What are the remakes of 'Yojimbo'?", ("P4969",)),
        ("How many movies did Spielberg make?", ("P57",)),
        ("how many films did Spielberg made?", ("P57",)),
        ("Which movies has Nolan helmed?", ("P57",)),
        ("When was 'Jaws' made?", ("P577",)),
        ("Where was 'Jaws' made?", ("P495", "P27")),
        ("Did 'Madison Smith' act in 'Dunkirk'?", ("P161",)),
        ("Who wrote the music for 'Jaws'?", ("P86",)),
        ("What's the IMDb rating of 'Dunkirk'?", ("http://ddis.ch/atai/rating",)),
        ("What is the IMDb id of 'Dunkirk'?", ("P345",)),
    ],
)
def test_rules_map_common_phrasings_to_predicates(detector, question, predicates):
    assert first_predicates(detector, question) == predicates


def test_graph_labels_cover_relations_without_a_rule(detector):
    matches = detector.find(normalize("What is the MPA film rating of Interstellar?").split())
    assert (URIRef(WDT + "P1657"),) in [match.predicates for match in matches]


def test_matches_report_their_word_range(detector):
    words = normalize("When did Arrival come out").split()
    match = detector.find(words)[0]
    assert words[match.start : match.end] == ["come", "out"]


def test_question_without_a_relation_has_no_match(detector):
    assert detector.find(normalize("Tell me something nice").split()) == []


def test_the_ai_act_is_not_acting(detector):
    assert detector.find(normalize("Could you give me the AI act?").split()) == []


def test_what_about_is_not_the_main_subject(detector):
    matches = detector.find(normalize("what about the sequel?").split())
    assert (URIRef(WDT + "P921"),) not in [match.predicates for match in matches]
