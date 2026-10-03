# Data

The course datasets live on Nuvolos in `/space_mounts/atai-hs26/dataset` and are not versioned here. That folder is shared with other teams, so nothing is ever written to it. `atai_agent/config.py` picks that location automatically on Nuvolos; elsewhere it falls back to this folder. `ATAI_DATA_DIR` overrides both.

Content of the Nuvolos folder:

- `graph.nt`: knowledge graph in N-Triples format, about 2.4 million triples (`ATAI_GRAPH_PATH` points to another file name or location)
- `plots.csv`, `user_comments.csv`: movie text data
- `user_ratings.csv`, `item_ratings.csv`: movie ratings

Not released yet: the pre-trained graph embeddings (stage 2) and the document collection on AI ethics and regulation (stage 5).

Derived files such as caches and indexes go to `data/processed/` (`ATAI_CACHE_DIR`).
