# Health support MCP server

An MCP server that helps a healthcare support team sort incoming requests and find the right internal procedure.
Requests are classified by a model running on your own machine (Qwen, served by vLLM).

All procedures, messages and patient documents are fictional; some were generated with AI.

## Tools

| Tool | What it does |
|---|---|
| `classify_request` | category, urgency and one-sentence summary of a request (local model only) |
| `classify_document` | type of a document in `documents/` (local model only, the content is never returned) |
| `search_knowledge_base` | finds the most relevant passages in `knowledge_base/*.md` |
| `ask_llm` | free question to Qwen, or to Gemini if cloud use is enabled |
| `model_info` | shows the current model configuration |
| `usage_stats` | speed and token use of the local model since the server started |

## Install

Requires Python 3.10 or later.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

## Run

Serve the model locally:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
```

Then try the tools with MCP Inspector:

```bash
npx @modelcontextprotocol/inspector python server.py
```

## Results

Measured with `Qwen2.5-7B-Instruct-AWQ` on a Colab GPU, on fictional examples:

| Test | Correct |
|---|---|
| Category of the request | **18/20** |
| Medical emergencies detected | **2/2** |
| Urgency level (low, medium, high) | 9/20 |
| Document type, with its title | 6/7 |
| Document type, without its title | 7/7 |

- **Urgency is the weak point.** The model usually rates requests as more urgent than expected, and the prompt does not define the three levels yet.
- **Summaries can be wrong.** Asked whether the company hires interns, the model wrote that it does not, which it cannot know.
- **The health data flag missed all four medical messages.** It relies on a short word list.

These test sets are small: the figures describe this demo, not how it would perform in real use.

### Speed and token use

Same setup, one request at a time:

| | `classify_request` | `classify_document` |
|---|---|---|
| Time to first token (median) | 0.04 s | 0.07 s |
| Latency (median / slowest 5%) | 0.99 s / 1.35 s | 0.17 s / 0.29 s |
| Output speed (median) | 39 tokens/s | 37 tokens/s |
| Tokens per request (in / out) | 84 / 39 | 262 / 5 |

- **Writing the answer takes almost all the time.** A request returns about 39 tokens, mostly the summary, at 39 tokens per second.
  Dropping the summary when it is not needed would make classification several times faster.
- **The first token comes very fast**, partly because the server had already read these prompts during the earlier tests.

## Evaluate

With the model running, score it on 20 fictional messages (`eval/messages.json`):

```bash
python eval/evaluate.py
```

It reports correct categories, correct urgency levels, detected emergencies, and lists every mistake.

To score document recognition, with and without the titles:

```bash
python eval/evaluate_documents.py
```

### Speed and token use

```bash
python eval/benchmark.py
```

| Metric | Meaning |
|---|---|
| Time to first token | wait before the answer starts: network, queue and reading of the prompt |
| Latency | wait until the answer is complete |
| Output speed | tokens generated per second, once the first token is out |
| Tokens in / out | size of the prompts and of the answers, as counted by the model server |

Requests are sent one at a time, so this does not show how the server behaves under load. vLLM also reuses the start of prompts
it has already read, which makes repeated runs faster: restart it for a comparable measurement.

No GPU? Open `colab_demo.ipynb` in Google Colab: it starts the model and runs everything.

## Tests

The model is replaced by a fake one, so the tests need no GPU and take a few seconds:

```bash
uv pip install pytest
pytest
```

They check the code and the data protection rules. The quality of the answers is measured by the scripts in `eval/`.

## Data protection

- `classify_request` and `classify_document` always use the local model.
- Patient documents are in `documents/`, which `search_knowledge_base` never reads.
- There is no user authentication: a real service would need access rights for each document.
- `ask_llm` refuses Gemini unless `ALLOW_CLOUD=true`.
- **The MCP client matters too.** If the client itself relies on a cloud model, that model sees the messages before
  this server does. With real health data, use a client that runs on a local model.

## Limitations

- The search counts matching words. Embeddings would handle synonyms and spelling mistakes.
- `may_contain_health_data` relies on a short word list and misses many cases. It is a hint, not a safeguard.
- Urgency levels and summaries must be checked by a person.


## When should I use MCP over REST API?

Use MCP when:

1. You are building AI agents that need to execute business operations.

2. You want multiple AI applications to reuse the same integrations.

3. You need dynamic discovery of tools and capabilities.

4. You want to expose enterprise systems through a standardized AI integration protocol.

## License

Copyright 2026 Yannick Bouillard. Released under the [Apache License 2.0](LICENSE).
