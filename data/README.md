# Data

The course datasets live on Nuvolos in `/space_mounts/atai-hs26/dataset` and are not versioned here. That folder is shared with other teams and is only read. `atai_agent/config.py` selects it automatically on Nuvolos and falls back to this folder elsewhere. `ATAI_DATA_DIR` overrides both.

Content of the Nuvolos folder:

- `graph.nt`: knowledge graph in N-Triples format, about 2.4 million triples (`ATAI_GRAPH_PATH` selects another file name or location)
- `plots.csv`, `user_comments.csv`: movie text data
- `user_ratings.csv`, `item_ratings.csv`: movie ratings of 100 users, used to rank recommendations (`ATAI_DATA_DIR` locates them with the graph)

The documents of the RAG stage go to `data/rag/` (`ATAI_RAG_DIR`): `scripts/fetch_rag_documents.py` downloads the EU AI Act and the encyclical Magnifica Humanitas, and `scripts/extract_course_script.py` extracts the chapters on AI ethics and law from the course script PDF.

Derived files such as caches and indexes go to `data/processed/` (`ATAI_CACHE_DIR`). Model weights are downloaded to `data/processed/huggingface/` (about 5 GB for the three models of the `small` profile, 7.5 GB more for the chat model of the `large` profile) unless `HF_HOME` sets another Hugging Face cache.
