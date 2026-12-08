# Conversations

`rooms.jsonl` holds whole chatroom conversations: small talk, factual questions, recommendation dialogues and questions on the AI Act mixed in one room, as people write in the final evaluation. `scripts/evaluate_conversations.py` replays each room in one conversation, with the tags of the final evaluation, and checks every reply.

The other sets check one component on single questions (`routing/`, `rag/`) or one recommendation dialogue at a time (`recommendations/`). This one checks what only shows in a conversation: short answers that make sense after the reply before them ("ok cool", "and something different?"), a question on the AI Act in the middle of a dialogue, and small talk before a question ("Ok, perfect thanks! who directed Alien?").

- `source: speakeasy 2026-12-03`: rooms of a test on Speakeasy with the small model, with the replies that went wrong.
- `source: event4`: a dialogue of the evaluation 4 event, with its typo ("go ahad").
- `source: team`: rooms written to cover the answers the dialogue rules do not read, small talk and lead-in words. The code was adjusted until they passed, so their score is optimistic.

## Format

One JSON object per line:

```json
{"name": "something different after a genre", "source": "team",
 "turns": [{"say": "Recommend me a horror movie", "tag": "REC.",
            "films_all": [{"kind": "genre", "name": "horror film"}]},
           {"say": "and something different?", "tag": "REC.", "fresh": true,
            "films_none": [{"kind": "genre", "name": "horror film"}]}]}
```

Each turn has `say`, the user's message, and any of these checks on the reply:

| Key | Meaning |
|---|---|
| `tag` | the tag the reply opens with: `FACTUAL`, `REC.`, `GUARDRAILS`, `RAG`, or `""` for none (small talk) |
| `has` | the reply contains each of these words (case ignored) |
| `lacks` | the reply contains none of these words |
| `once` | each of these words appears at most once |
| `fresh` | no film recommended in this reply was recommended earlier in the room |
| `films_all` | every film recommended in this reply has the relation (`kind` as in `atai_agent/recommend/films.py`, `name` as the label of the graph) |
| `films_none` | no film recommended in this reply has the relation |
| `example` | the reply may end with an example question; without it, a reply that does fails |
| `models_only` | the turn is checked only with `--models` (its answer needs the retrieval or language models) |

A film counts as recommended in a reply when the dialogue showed it and the reply names it.

## Running it

```
python scripts/evaluate_conversations.py                    # rules only, as in the first seconds after a start
python scripts/evaluate_conversations.py --models           # with the models of the machine's profile
python scripts/evaluate_conversations.py --room "small talk" --verbose
```
