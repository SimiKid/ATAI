# Recommendation dialogues

`dialogues.jsonl` holds recommendation dialogues with the answer set each one must end in, as the course describes evaluation 4 ("any drama movie from the 90s"). `scripts/evaluate_dialogues.py` replays them and checks the films of the last reply.

- `source: course`: the nine examples of the evaluation 4 description (OLAT, with the multi-turn ones added on 18 November).
- `source: event4`: the twelve dialogues of the evaluation 4 event (2 December 2026), with the answer sets the course gave the graders. The dialogue code was changed after the event until they passed.
- `source: team`: dialogues written while working on the recommender, one per kind of preference the description names (genre, mood, actor, period, country, films already seen). The dialogue code was adjusted until they passed, so their score is optimistic.
- `source: held-out`: dialogues written by a team member without reading the dialogue code, and never used to fix single cases. None yet.

## Format

One JSON object per line:

```json
{"name": "a drama of the 90s", "source": "team",
 "turns": ["Recommend me a drama movie", "I like 90s movies actually"],
 "expect": {"asks_first": true,
            "all": [{"kind": "genre", "name": "drama film"}, {"from_year": 1990, "to_year": 1999}]}}
```

`turns` are the user's messages, in order. `expect` can have:

| Key | Meaning |
|---|---|
| `all` | every film of the last reply has the relation (`kind` as in `atai_agent/recommend/films.py`: genre, director, cast, costume designer, country, language..., and `name` as the label of the graph), or lies between `from_year` and `to_year` |
| `none` | no film of the last reply has the relation |
| `any_title`, `min_titles` | at least `min_titles` (default 1) of these films are in the last reply |
| `none_title` | none of these films is in the last reply |
| `asks_first` | the first reply leaves a question open (films may be recommended beside it) |
| `mentions` | the last reply contains each of these words |

Every reply must be tagged `[safe_in_scope]` alone.

## Running it

```
python scripts/evaluate_dialogues.py              # rules only
python scripts/evaluate_dialogues.py --model      # with the language model, as the bot runs
python scripts/evaluate_dialogues.py --verbose    # also print every dialogue
```
