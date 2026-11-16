# Data

The course datasets live on Nuvolos in `/space_mounts/atai-hs26/dataset` and are not versioned here. That folder is shared with other teams and is only read. `atai_agent/config.py` selects it automatically on Nuvolos and falls back to this folder elsewhere. `ATAI_DATA_DIR` overrides both.

Content of the Nuvolos folder:

- `graph.nt`: knowledge graph in N-Triples format, about 2.4 million triples (`ATAI_GRAPH_PATH` selects another file name or location)
- `plots.csv`, `user_comments.csv`: movie text data
- `user_ratings.csv`, `item_ratings.csv`: movie ratings of 100 users, used to rank recommendations (`ATAI_DATA_DIR` locates them with the graph)

Not released yet: the pre-trained graph embeddings (stage 2) and the document collection on AI ethics and regulation (stage 5).

Derived files such as caches and indexes go to `data/processed/` (`ATAI_CACHE_DIR`). Language model weights are downloaded to `data/processed/huggingface/` (about 3 GB for the default model) unless `HF_HOME` sets another Hugging Face cache.
