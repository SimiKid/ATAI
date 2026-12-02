# Libraries and models

Every external library and pre-trained model used by the agent is listed below with its purpose; each one is added when it is introduced.

## Agent

| Library / model | Used for | Stage |
|---|---|---|
| speakeasypy (course-provided, vendored) | Speakeasy client: login, event stream, posting messages | 1 |
| openapi, requests, sseclient, alive-progress | Dependencies of the Speakeasy client; requests, sseclient and urllib3 (a dependency of requests) are also used directly to detect and renew a broken connection | 1 |
| python-dotenv | Loading credentials and settings from `.env` | 1 |
| certifi | CA certificate bundle for verifying HTTPS connections to Speakeasy | 1 |
| rdflib (with its dependency pyparsing) | Loading the knowledge graph into memory and evaluating SPARQL queries | 1 |
| rapidfuzz | Fuzzy matching of misspelled entity names against the labels of the knowledge graph | 2 |
| torch (PyTorch) | Tensor library that runs the language model on the CPU, an NVIDIA GPU (CUDA) or Apple silicon (MPS) | 3 |
| transformers (with its dependencies huggingface_hub, tokenizers and safetensors) | Downloading and loading the chat model, applying its chat template and generating replies | 3 |
| Qwen/Qwen2.5-1.5B-Instruct (Qwen team, Alibaba Cloud; Apache-2.0 licence) | Open-weight instruction-tuned chat model (1.5 billion parameters) for the guardrail labels and for wording answers | 3 |
| Qwen/Qwen3-4B-Instruct-2507 (Qwen team, Alibaba Cloud; Apache-2.0 licence) | Open-weight instruction-tuned chat model (4 billion parameters) that writes the RAG answers from the retrieved passages | 5 |
| BAAI/bge-small-en-v1.5 (Beijing Academy of Artificial Intelligence; MIT licence) | Embedding model (33 million parameters) that finds passages of the RAG documents by the meaning of a question | 5 |
| BAAI/bge-reranker-v2-m3 (Beijing Academy of Artificial Intelligence; Apache-2.0 licence) | Reranker (568 million parameters) that scores how well each candidate passage answers a question | 5 |

The other model presets of `atai_agent/llm/presets.py` are only loaded when `ATAI_LLM_MODEL` selects one; whichever model is used at an evaluation replaces the Qwen2.5-1.5B row above in the report.

## Development tools

Not part of the running agent; listed for completeness.

| Tool | Used for |
|---|---|
| pytest | Unit and regression tests |
| ruff | Linting and formatting |
| pre-commit | Running ruff and basic file checks before each commit |
| numpy | Rating matrix and cosine similarities of the recommendation evaluation (`scripts/evaluate_recommendations.py`); installed with torch |
| pypdf | Reading the text and the outline of the course script PDF when its chapters on AI ethics and law are extracted for the RAG stage (`scripts/extract_course_script.py`); the running agent only reads the extracted text |
