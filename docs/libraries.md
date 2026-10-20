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

## Development tools

Not part of the running agent; listed for completeness.

| Tool | Used for |
|---|---|
| pytest | Unit and regression tests |
| ruff | Linting and formatting |
| pre-commit | Running ruff and basic file checks before each commit |
