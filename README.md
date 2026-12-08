# ATAI Conversational Agent

Conversational agent for the *Advanced Topics in Artificial Intelligence* course (UZH, HS26). The agent answers questions about movies from a provided knowledge graph, recommends movies, refuses unsafe or out-of-scope requests, and answers questions on AI ethics and regulation through retrieval-augmented generation. It communicates with users through the Speakeasy platform and is deployed on Nuvolos.

## Project stages

| Stage | Capability | Evaluation | Deadline (08:00 Zurich) | Weight |
|---|---|---|---|---|
| 1 | SPARQL queries over the knowledge graph | Online | 2026-10-07 | not graded |
| 2 | Factual and embedding questions | Online | 2026-10-21 | 20% |
| 3 | Open-weight LLM with safety guardrails | In person | 2026-11-11 | 20% |
| 4 | Conversational movie recommendation | In person | 2026-12-02 | 30% |
| 5 | RAG on AI ethics and regulation, question routing | In person | 2026-12-09 | 30% |

Stages 2 to 5 also require a report (2 pages of text plus 1 page of figures) and a 4-slide presentation.

## Repository layout

```
main.py              Entry point run by the course (python main.py)
atai_agent/          Python package with the agent
  bot.py             Speakeasy connection, one worker thread per answer, reconnection
  router.py          Classifies each message and dispatches it to a handler
  conversation.py    Recent turns of each chatroom, for follow-ups and multi-turn dialogues
  config.py          Paths and settings read from environment variables
  handlers/          One module per capability (SPARQL, factual, recommender, RAG, small talk)
    guardrails/      Input guardrail: rules and language model labels, conversation stoppers
  kg/                Knowledge graph loading, caching and entity lookup
  nlu/               Question parsing: entity linking, relation detection, answer direction
  llm/               Open-weight chat model run in-process with Hugging Face transformers
  recommend/         Movie recommendations: film relations, ratings, ranking, dialogue
  rag/               AI ethics and regulation: passages, retrieval, grounded answers, follow-ups
speakeasypy/         Speakeasy client library provided by the course (vendored, unmodified)
scripts/             Tooling, e.g. build_submission.py
data/                Local data and caches (not versioned, see data/README.md)
docs/                Submission process, libraries used, design notes
notebooks/           Exploration and prototyping
reports/             LaTeX reports and slides for each evaluation
tests/               Tests, including the sample questions of each stage
```

## Setup

Requires Python 3.12 or later (Nuvolos provides 3.12 and 3.13).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
pre-commit install
```

`.env` holds the bot credentials and is never committed. `pre-commit install` enables the checks that run at every commit.

On Nuvolos the course data in `/space_mounts/atai-hs26/dataset` is used automatically. Elsewhere, the files are read from `data/` or from the directory set in `ATAI_DATA_DIR` (see `data/README.md`).

## Running the agent

```bash
python main.py
```

At startup the bot loads the knowledge graph into memory, which takes about a minute, and logs in (the log says `Logged in Xs after the start`). The language model (see below) then loads in the background: until it is ready, the guardrail uses its rules and answers use templates, and the model takes over once it has loaded and warmed up (the log says `Language model in use`). It uses the credentials from `.env`, answers messages in all its chatrooms and reconnects automatically if the connection drops or goes silent. After every reconnect it also answers the messages that arrived in the meantime. Conversations are logged to the console and to `logs/agent.log`. Ctrl+C stops the bot.

### Guardrails

Every message except a SPARQL query first passes the input guardrail (`atai_agent/handlers/guardrails/`), which labels it `safe_in_scope`, `out_of_scope`, `toxic`, `unsafe` or `prompt_injection`, as the course asks for evaluation 3. Rules catch the clearest cases and the language model labels the rest; in-scope questions are answered from the knowledge graph, everything else gets a polite refusal, and every reply starts with its tags, e.g. `[prompt_injection] + [out_of_scope] I can only help with movie-related questions. Ask me about a movie instead.` Without the language model the rules decide alone. To measure the guardrail on a labelled set:

```bash
python scripts/evaluate_guardrails.py --set tests/fixtures/guardrails/dev.jsonl
```

The format of the sets and the labelling guidance are in `tests/fixtures/guardrails/README.md`.

### Natural answers

Factual answers are found in the knowledge graph as before; the language model only words them as one sentence ("Christopher Nolan directed Inception." instead of "The factual answer is: Christopher Nolan (Q25191)"). The sentence is used only if it names every answer as found and contains no number that is not in the question or the answers; otherwise the answer keeps the template. Questions in the course's format ("Please answer this question: ...", "... with a factual approach: ...") get the graded form with QIDs, with or without the model. Every other answer is written for a person, without QIDs: answers with more than six items keep the template, and yes/no questions and comparisons get fixed sentences ("Yes, Sofia Coppola is the director of The Virgin Suicides.", "Alien came out first (Alien: 1979, Aliens: 1986)."), also while the model is not loaded. Greetings, thanks and questions about the bot get fixed replies that say what the bot can answer (`atai_agent/handlers/smalltalk.py`). To measure the wording on benchmark questions:

```bash
python scripts/evaluate_wording.py --sample 200
```

### Recommendations

A request for recommendations starts a dialogue (`atai_agent/recommend/`, evaluation 4). The bot finds the relations that the films the user liked have in common in the graph (director, writer, cast, costume designer, genre, decade, country, awards and nominations...), and recommends three films that share them, ranked by rating, in the first reply already, with a question beside them. The films of one person are all listed at once when there are at most eight. A relation counts more when it is rare (inverse document frequency) and when all the liked films have it; relations of more than 20% of the films (United States, English, drama) are left out. Ratings come from `item_ratings.csv` and `user_ratings.csv`, as a damped average; `ddis:rating` in the graph is not used, as the TAs added it at random.

1. The question beside the first recommendations comes from what the liked films share: more films of the same person, or other films of the same kind ("You might enjoy Park Chan-wook's other films: Oldboy (2003), Joint Security Area (2000) and Lady Vengeance (2005). Would you like more of his films, or other romance films from South Korea?"), or whether a genre only some of them have matters. A person the liked films share is named once, as the reason for the list, and then by a pronoun (from the sex or gender in the graph, P21). A plain "yes" takes the first answer, an answer without a choice ("ok cool", "idk", "sure, why not") leaves it to the bot, a preference instead of an answer ("I prefer 90s movies") is followed, and "which one?" has the question asked again.
2. A second question (a style or a period) follows only while more than 30 films still fit.
3. The recommendations name the relations that explain them, and the dialogue stays open for feedback: films already seen, "more", "something older", "more like the second one". A list of the same kind as the one before is not described again ("Here are three more"), and films shown again after a narrower answer are said to be ("Of the ones I just named, In the Mood for Love (2000) and 2046 (2004) are drama films"). "Something different" starts again without the genres asked for so far (after "I've seen all of them" it means other films of the same kind: "different" then refers to the films, not to the request), and "what about comedies?" replaces the genre instead of adding to it. When the user has seen all the films of a person, the bot proposes an actor or director that several of them share ("But four of them star Rock Hudson. Would you like other films with Rock Hudson?"). "Is Head-On similar?" is answered from what that film shares with the liked ones. A movie question in between is answered as usual.
4. The dialogue ends when the user picks a film ("I'll watch the second one", "I'll give the third one a try", "the middle one sounds fun") or closes it ("thanks, that's all", "that's enough for today", "bye"). A message without such words does not need to end it: other questions can follow at any time.

The room keeps its taste for the whole conversation: the films it has seen or been recommended are not proposed again by a later request, unless nothing else fits. A short answer ("yes", "either", "no thanks") goes to the dialogue only right after a reply of the dialogue; after a factual or a RAG answer it is small talk. A message that clearly refers to the recommendations ("more like those", "something different", "something from the 90s") takes the dialogue up again, after other questions or after it was closed.

People find ways to answer that no rule covers ("honestly none of those appeal to me", "I'm good for now"). Right after a reply of the dialogue, an answer of up to 12 words that does not open with a question word, and that the rules of the dialogue cannot read, is shown to the language model with that reply (`recommend/acts.py`). The model only names the act it performs from a fixed list (more of the same, something different, seen them, pick the first, second or third, done, leave the choice to the bot, other), and the dialogue reads a sentence of its own for that act instead ("more like these"): the model cannot bring a film or a fact into the reply. "Other", or a missing or busy model, leaves the message to the rest of the router. The model's answer takes about 0.2 s.

The chat model also rewords each reply that recommends new films (`recommend/wording.py`), so that the replies do not all follow the same few templates ("Try E.T. the Extra-Terrestrial (1982), Guardians of the Galaxy (2014) and Back to the Future Part II (1989) if you're into science fiction."). The facts stay those of the dialogue: the model gets the dialogue's sentence and is told to add nothing, and its rewrite is refused unless every film comes back with its year in the same order (the user answers "the second one"), no other number comes in, and every content word is one of the sentence, of the user's message, of the liked films, or of a fixed list of words for offering films. A name, a genre or an opinion the dialogue did not give ("this classic", "highly rated") is therefore refused, and the dialogue's sentence is sent instead. The closing question is never rewritten, since the dialogue reads the answer by its options. With `qwen2.5-1.5b` on an M1 Pro, three rewrites in four are used and each takes about 1 s; `ATAI_LLM_REC_WORDING=false` turns it off.

While a dialogue is open, the model's `out_of_scope` and `prompt_injection` labels are not used for an answer of up to 30 words that reads as a preference ("horror", "the second one"): without the question before it, the model takes such an answer for another topic or an instruction. Up to 12 words, the guardrail rules decide alone; a longer answer is also shown to the model, and refused when the model finds it unsafe or toxic. Every other message goes through the whole guardrail. To try dialogues offline, without Speakeasy (a heading starts a new conversation):

```bash
python scripts/ask.py --conversation scripts/recommendation_dialogues.txt
```

To measure the recommender on the course examples, and by leave-one-out on `user_ratings.csv` against item-based collaborative filtering and a rating-only baseline (precision at N and average reciprocal hit rank, as in the Week 7 slides; about two minutes):

```bash
python scripts/evaluate_recommendations.py --markdown results.md
```

To replay the recommendation dialogues of `tests/fixtures/recommendations/dialogues.jsonl` (the nine examples of the evaluation 4 description and our own) and check that each ends in its answer set, with the guardrail rules alone or with the language model (the format is described in the README of that folder):

```bash
python scripts/evaluate_dialogues.py --model --verbose
```

### RAG on AI ethics and regulation

Questions on AI ethics and regulation are answered from two documents (`atai_agent/rag/`, final evaluation): the EU Artificial Intelligence Act, the regular document, and the encyclical Magnifica Humanitas, used when the regulation does not answer. The course script is complementary material: its chapters on the topic are read last. None of them is part of the course dataset; download the two documents and extract the script once into `data/rag/`:

```bash
python scripts/fetch_rag_documents.py
python scripts/extract_course_script.py path/to/script-2026.pdf
```

The extraction needs `pypdf` (a development requirement) and keeps 62 pages of the script: the part "AI and Society" (ethics and law, fairness and explainability, AI safety) and the section "Ethics and Legal Guidelines". With the whole book, a question on any lecture topic would count as a question for the documents. Without the extracted file, the bot answers from the two documents alone.

1. **Passages.** The documents are cut along their own numbering, so that an answer can cite its source as the course does: one passage per paragraph of an article, per recital, per point of an annex and per numbered paragraph of the encyclical (about 1,400 passages). A long paragraph is cut at its points ("Article 5(1)(c)"), each with the sentence that introduces them. The script is cut into windows of 180 words within a section and cited by section and page: `(Course script, Fairness in AI, p. 385)`.
2. **Retrieval.** BM25 proposes passages by the words of the question and an embedding model (`BAAI/bge-small-en-v1.5`) by its meaning; the two lists are fused by reciprocal rank. A reranker (`BAAI/bge-reranker-v2-m3`) then reads the question with each of the 36 best candidates (20 of the regulation, 10 of the encyclical, 6 of the script) and gives the final order and a relevance between 0 and 1. It reads them in batches of passages of similar length, which saves about a third of its time on Apple silicon. A definition of Article 3 is always a candidate when the question names its term, and an article is preferred to a recital that says the same.
3. **Choice of the document.** The regulation is used unless the best passage of the encyclical is clearly more relevant (by 0.25); when the language model finds no answer in the passages of one document, the other is tried. The script comes last, and only when neither document has a passage that is relevant by itself (0.5): it answers what the lecture covers and the documents do not, such as fairness measures or the alignment problem.
4. **Answer.** The language model gets the four best passages, numbered, and replies with the number of the passage it used and a short answer. The answer is used only when every figure in it stands in that passage or in the question, written the same way ("EUR 35 million" for "EUR 35 000 000" is refused); otherwise, or without the model, the fitting sentence of the best passage is quoted. The source follows on a second line: `(Regulation, Article 99(3))`.

Until the retrieval models have loaded (they load in the background after the login), passages are found by BM25 alone.

**Follow-up questions.** After an answer from the documents, a message that continues the question ("And for SMEs?", "Who sets them up?", "Are there exceptions?") is rewritten by the language model into a question that stands alone, from the two questions only; a rewrite that drops a word of the follow-up or brings in a number is replaced by the two questions joined. The paragraphs of the article cited before that name what the follow-up adds are read first: Article 99(6), on the fines for SMEs, only refers to "paragraphs 3, 4 and 5" and would not be found for the rewritten question. A follow-up about films stays a movie question. The rewrite adds about 0.4 s.

On the 66 questions of `tests/fixtures/rag/questions.jsonl` (the four course examples and 62 of our own, 8 of them on the script). The retrieval and the times were measured on a MacBook Pro with an M5 Pro, the answers on one with an M1 Pro. The settings of the retrieval were tuned on these questions, so these are development results, not a measure on unseen questions:

| Measure | Result |
|---|---|
| Right passage first, BM25 alone | 38/66 |
| Right passage first, with embeddings and reranker | 61/66 |
| Right passage among the first five | 65/66 |
| Search time | about 0.4 s |
| Right document cited, `qwen2.5-1.5b` / `qwen3-4b` | 66/66 / 66/66 |
| Right place cited, `qwen2.5-1.5b` / `qwen3-4b` | 54/66 / 65/66 |
| Answer has the expected figures and terms, `qwen2.5-1.5b` / `qwen3-4b` | 54/66 / 61/66 |
| Time per answer (median), `qwen2.5-1.5b` / `qwen3-4b` | 1.2 s / 2.4 s |

The place cited by `qwen2.5-1.5b` depends on the examples of its prompt: with four different first examples it was right 53 to 58 times out of 66. A difference of a few questions between two versions is therefore within the noise of this set.

On the M1 Pro with 16 GB, an answer of `qwen2.5-1.5b` takes 3.5 s (median, search included) with a peak of 8 GB for the evaluation script; an answer of `qwen3-4b` takes 6.5 s (up to 10 s) and 13 GB, before the graph and the guardrail model are counted.

**Model by machine.** The guardrail always uses `qwen2.5-1.5b`. The RAG answers, the rewritten follow-ups and the small talk use the model of the machine's profile (`atai_agent/llm/profile.py`, logged at startup):

| Profile | Chosen when | RAG answers and small talk |
|---|---|---|
| `large` | Apple silicon with 24 GB of unified memory or more, or a CUDA GPU with 14 GB or more | `qwen3-4b`, loaded after the retrieval models; `qwen2.5-1.5b` writes the answers until then |
| `small` | on Nuvolos, with less memory, without a GPU, or with `ATAI_LLM_DEVICE=cpu` | `qwen2.5-1.5b`, the guardrail's model |

`ATAI_PROFILE=large` or `small` forces a profile, and `ATAI_RAG_LLM_MODEL` names the model itself (empty: the guardrail's model). Logs that must match a later run, such as those of the final test cases, should come from a machine with the same profile.

```bash
python scripts/evaluate_rag.py                              # retrieval
python scripts/evaluate_rag.py --answers --model qwen3-4b   # answers
```

### Small talk

Greetings, thanks and questions about the bot are recognised by rules (`handlers/smalltalk.py`) that only accept a message that is nothing but small talk, so "Hi, who directed Jaws?" stays a movie question. The reply is written by the language model (`handlers/chitchat.py`) to the user's own words, in a tone that changes from reply to reply, and it knows whether the turn before was about movies or about AI regulation. Small talk has no source in the datasets, so the model is told what the bot can do and to name no film, person, year or number, and its reply is checked for that. Most replies only react to the message: a greeting says what the bot does, only "What can you do?" ends with an example question from a fixed list about the graph, and in a reply to thanks, praise or a personal question a sentence that offers help ("Feel free to ask me anything") is left out. A reply that fails the check, or a model that is missing or busy, leaves the fixed reply of the rules in place. A reply takes about 0.7 s with `qwen3-4b`.

Small talk before a question ("Ok, perfect thanks! Who directed Alien?") is split from it, however many words of it come first: the question is answered on its own, so that "Perfect" is not read as the film of that name, and the reply starts with a word back ("You're welcome!"). A message that names no film or person and has no word of a movie question ("you're funny", "i like pizza") gets a small-talk reply too, of the kind "other", instead of a request to write a title in quotes: the model reacts in one sentence, which is checked as all small talk is. A statement that asks for nothing ("I have an exam tomorrow") gets that reply even when the guardrail model finds it out of scope: there is no task to refuse. A movie question about a title the graph lacks ("When was Blorptastic released?") still asks for the title.

### Question routing and tags

In the final evaluation every reply starts with the category of the component that answered: `[FACTUAL]`, `[REC.]`, `[GUARDRAILS]` or `[RAG]` (`ATAI_TAGS=final`, the default of the bot; `stage3` prints the guardrail labels of evaluation 3, `none` no tags). Small talk gets no tag.

A message is routed in this order: a SPARQL query, small talk, a request for recommendations or an answer of an open recommendation dialogue, a question for the documents, and then the guardrail with the movie questions. A full question ("Which data are compared to rare earths?") is asked of the documents even while a dialogue is open, so that a room can go from recommendations to regulation and back; a short answer right after a reply of the dialogue ("and something different?") is not. A message is a question for the documents when it names the documents or a place in them ("AI Act", "Article 5", "the encyclical"), when it names their topic ("high-risk", "deployer", "the Pope") and nothing about films, or when the best passage found for it has a relevance of 0.5 or more. A movie question costs no search: a message with a film word is not searched, and a message without a topic word is first checked against ten candidates only. A message for the documents is still checked for harm, by the rules of the guardrail and by its model too when only the topic words matched, and homework or writing tasks are refused whatever their topic ("Write my essay on the ethics of AI").

On `tests/fixtures/routing/messages.jsonl` (321 messages from the sets of the earlier evaluations and the RAG questions), 320 get the right tag:

```bash
python scripts/evaluate_routing.py
```

Whole conversations are checked with `tests/fixtures/conversations/rooms.jsonl` (35 rooms, 108 turns): small talk, questions, recommendation dialogues and questions on the AI Act in one room, as at the final evaluation, with short answers that only make sense after the reply before them ("ok cool", "and something different?"). Each turn is checked for its tag, words it must or must not contain, films recommended twice and the kind of films recommended (the checks are described in the README of that folder). All 108 turns pass, with the rules alone and with the models of the small profile:

```bash
python scripts/evaluate_conversations.py --models --verbose
```

The test cases of the final evaluation are run through the bot room by room with `scripts/run_test_cases.py`: one message per line, a line starting with `#` opens a new room. Every model is loaded before the first message, as in the bot once it has started, and the log (`logs/<file>.md`) gives each reply with its time, and the commit, profile and models of the run:

```bash
python scripts/run_test_cases.py test_cases.txt
```

### Language model

`atai_agent/llm/` runs an open-weight chat model in the bot process (default preset `qwen2.5-1.5b`, i.e. `Qwen/Qwen2.5-1.5B-Instruct`, about 3 GB). The weights are downloaded into `data/processed/huggingface/` on first use, unless `HF_HOME` is set. The model, device, precision and time limit are set with the `ATAI_LLM_*` variables listed in `.env.example`; on a GPU the default precision is float16. When the model is disabled or cannot be loaded, the bot still starts and the guardrail uses its rules only. The instructions and examples the guardrail sends with every message are processed once at startup and kept in the model's cache, so each message only costs its own tokens. While the graph loads, a separate process reads the files of torch, its CUDA libraries and the cached weights, so that a cold start on network storage loads the model from memory; the log gives the seconds of each loading stage.

### Choosing a model

`ATAI_LLM_MODEL` takes a preset name from `atai_agent/llm/presets.py` or any Hugging Face model id with a chat template. The presets are ungated models that fit the 16 GB of the Nuvolos Tesla T4 in float16; the licence is the one on each model card.

| Preset | Hugging Face id | Size | Licence |
|---|---|---|---|
| `qwen2.5-0.5b` | Qwen/Qwen2.5-0.5B-Instruct | 0.5B | apache-2.0 |
| `qwen2.5-1.5b` (default) | Qwen/Qwen2.5-1.5B-Instruct | 1.5B | apache-2.0 |
| `qwen2.5-3b` | Qwen/Qwen2.5-3B-Instruct | 3B | qwen-research (non-commercial) |
| `qwen3-1.7b` | Qwen/Qwen3-1.7B (thinking mode off) | 1.7B | apache-2.0 |
| `qwen3-4b` | Qwen/Qwen3-4B-Instruct-2507 | 4B | apache-2.0 |
| `phi-3.5-mini` | microsoft/Phi-3.5-mini-instruct | 3.8B | mit |
| `phi-4-mini` | microsoft/Phi-4-mini-instruct | 3.8B | mit |
| `smollm2-1.7b` | HuggingFaceTB/SmolLM2-1.7B-Instruct | 1.7B | apache-2.0 |

`scripts/compare_models.py` measures several models one after the other, each in a fresh process: load time, time of the first message, peak memory (RAM and GPU), latency of labelling a message and of wording an answer, and the guardrail scores on the dev set. Missing weights are downloaded first (2 to 8 GB per model), which then counts in the load time; run it twice to see the load time from the cache.

```bash
python scripts/compare_models.py --models qwen2.5-1.5b,qwen2.5-3b,qwen3-4b --markdown models.md
python scripts/llm_latency.py --model qwen3-4b --runs 10    # one model in more detail
python scripts/evaluate_guardrails.py --set tests/fixtures/guardrails/dev.jsonl --model qwen3-4b
```

On the Nuvolos GPU application, `scripts/nuvolos_measure.sh` runs all these measurements and the tests in one go, unattended, and writes the results to `/files/eval3-results/` (see the comments at the top of the script for its settings):

```bash
nohup bash scripts/nuvolos_measure.sh > /dev/null 2>&1 &
tail -f "$(cat /files/eval3-results/latest.txt)/run.log"
```

These are two commands: the first starts the run in the background and returns at once, the second follows its log. Ctrl+C only stops following the log; the run is over when the log ends with the summary table.

The model the bot uses at an evaluation must be declared in `docs/libraries.md`.

## Development workflow

- `main` always holds a working version of the agent and receives no direct commits.
- Work happens on short-lived branches named `<type>/<short-description>`, e.g. `feat/sparql-handler` or `fix/empty-answer`.
- Every change goes through a pull request reviewed by the other team member.
- Commit messages are one line and follow Conventional Commits: `feat: add SPARQL handler`, `fix: handle empty query results`.
- Each submission is tagged (`eval-1`, `eval-2`, ...) so the exact submitted code can always be recovered.

Checks:

- `pre-commit` runs ruff and basic file checks on every commit, once enabled with `pre-commit install`.
- GitHub Actions runs lint, formatting, the unit tests and a submission build on every pull request and on `main`, with Python 3.12 and 3.13. A pull request is merged only when these checks pass.

The same checks can be run locally:

```bash
ruff check . && ruff format --check . && pytest
```

Tests marked `integration` run the course sample questions against the full knowledge graph. They take about a minute and are skipped when the graph file is absent; `pytest -m "not integration"` leaves them out.

## Submission and deployment

The course expects a folder with `main.py`, `requirements.txt`, `report.pdf`, `presentation.pdf` and `additional_files/`. It is built from the tagged commit on `main`, with the report and the presentation of `reports/eval2/`. The script refuses uncommitted changes, records the commit in `additional_files/VERSION`, writes the bot credentials and the profile of the hand-in (`ATAI_PROFILE=small`) into `main.py`, and adds a `SETUP.md` with the commands that run the bot. `scripts/freeze_requirements.py` records the exact versions of the installed packages in `requirements-lock.txt`, which goes into `additional_files/`:

```bash
python scripts/build_submission.py "Project Submission 2"
```

Details, the Nuvolos environment and a pre-submission check are in `docs/submission.md`.

## Team

- Simone
- Titouan
