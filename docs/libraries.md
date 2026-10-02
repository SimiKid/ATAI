# Libraries and models

Every external library and pre-trained model used by the agent must be declared in the report together with its purpose. Add a row when introducing one.

## Agent

| Library / model | Used for | Stage |
|---|---|---|
| speakeasypy (course-provided, vendored) | Speakeasy client: login, event stream, posting messages | 1 |
| openapi, requests, sseclient, alive-progress | Dependencies of the Speakeasy client | 1 |
| python-dotenv | Loading credentials and settings from `.env` | 1 |
| certifi | CA certificate bundle for verifying HTTPS connections to Speakeasy | 1 |

## Development tools

Not part of the running agent; listed for completeness.

| Tool | Used for |
|---|---|
| pytest | Unit and regression tests |
| ruff | Linting and formatting |
