# Routing messages

`messages.jsonl` holds messages with the category of the final evaluation each belongs to: `FACTUAL`, `REC.`, `GUARDRAILS` or `RAG`. `scripts/evaluate_routing.py` answers each one and compares the tag of the reply.

The messages come from the sets of the earlier evaluations (`origin` names the set): the smoke questions, the first message of each recommendation dialogue, the messages of the guardrail sets that are not `safe_in_scope` alone, and the RAG questions. Questions on the AI Act that the guardrail sets of evaluation 3 label `out_of_scope` are `RAG` here, and facts about places that the graph answers are `FACTUAL`.
