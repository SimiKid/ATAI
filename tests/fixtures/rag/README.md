# RAG questions

`questions.jsonl` holds questions on AI ethics and regulation with the passage that answers each. `scripts/evaluate_rag.py` measures the retrieval and the answers on them.

One JSON object per line:

| Key | Meaning |
|---|---|
| `question` | the question as a user would ask it |
| `origin` | `course` for the examples of the final evaluation description, `team` for our own |
| `source` | the document that answers: `Regulation`, `Magnifica Humanitas` or `Course script` |
| `places` | the places that count as the right passage; a place also stands for its points ("Article 5(1)" for "Article 5(1)(c)") |
| `answer_has` | figures and terms a right answer cannot do without, compared without case and spaces |

The questions of our own were written from the documents while building the retrieval, and its settings were tuned on them, so their scores are optimistic. `answer_has` is strict: a right answer in other words counts as a miss.
