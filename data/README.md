# Data

The course datasets live on Nuvolos in `/space_mounts/atai-hs26` (read-only) and are not versioned here. `atai_agent/config.py` picks that location automatically on Nuvolos; elsewhere it falls back to this folder. `ATAI_DATA_DIR` overrides both.

Expected content (to be confirmed against the Nuvolos folder):

- `graph.nt`: knowledge graph in N-Triples format (`ATAI_GRAPH_PATH` points to another file name or location)
- pre-trained graph embeddings
- `plots.csv`, `user_comments.csv`: movie text data
- `user_ratings.csv`, `item_ratings.csv`: movie ratings
- document collection on AI ethics and regulation (RAG)

Derived files such as caches and indexes go to `data/processed/` (`ATAI_CACHE_DIR`), since the Nuvolos data folder is read-only.
