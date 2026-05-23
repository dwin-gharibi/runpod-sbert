# Runpod Sentence-Transformers (Embed · Rerank · Search · Cluster)

[![Runpod](https://api.runpod.io/badge/your-org/runpod-sbert)](https://console.runpod.io/hub/your-org/runpod-sbert)

Serverless GPU worker that exposes **one unified API** for text embeddings, cross-encoder reranking, semantic search, and clustering using [sentence-transformers](https://www.sbert.net/). Supports task chaining (search -> rerank), prompt-prefix conventions for BGE/E5 models, and precomputed corpus embeddings for fast re-querying.

## Features

- **Embedding generation** — encode any list of texts into dense vectors.
- **Pairwise / self similarity** — cosine similarity matrix between two text lists (or self-similarity).
- **Cross-encoder rerank** — high-quality reranking of `(query, candidate)` pairs.
- **Semantic search** — embed a query (or batch of queries) against a corpus (or precomputed embeddings) and return top-K nearest.
- **Clustering** — KMeans over text embeddings, returning labels + centers.
- **Task chaining** — call `["search", "rerank"]` in one request to retrieve and then rerank in a single trip.
- **Model swap per request** — override the encoder or reranker with any HF id (`model` / `reranker_model`).
- **Prompt prefix conventions** — auto-applies the BGE query prefix and E5 `query:` / `passage:` prefixes; override with `prompt_query` / `prompt_passage`.
- **Precision control** — `fp32`, `fp16`, `bf16`.
- **Process-wide model caching** — encoder and reranker are cached by `(model, device, precision)` / `(model, device)` for warm-start latency.

## Default models

| Role       | Default                          | Other popular options                                                                                                |
|------------|----------------------------------|----------------------------------------------------------------------------------------------------------------------|
| Encoder    | `BAAI/bge-base-en-v1.5`          | `sentence-transformers/all-MiniLM-L6-v2`, `intfloat/e5-large-v2`, `mixedbread-ai/mxbai-embed-large-v1`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Reranker   | `BAAI/bge-reranker-base`         | `cross-encoder/ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-large`, `mixedbread-ai/mxbai-rerank-base-v1`               |

Environment variables `SBERT_MODEL` and `SBERT_RERANKER` override the defaults globally; the per-request `model` / `reranker_model` fields override the env.

## Input schema

### Common fields

| Field             | Type                       | Default                            | Notes                                                                                       |
|-------------------|----------------------------|------------------------------------|---------------------------------------------------------------------------------------------|
| `tasks`           | `string[]`                 | `["embed"]`                        | Any subset of `embed`, `similarity`, `rerank`, `search`, `cluster`.                         |
| `model`           | `string`                   | env `SBERT_MODEL`                  | HF model id for the encoder.                                                                |
| `reranker_model`  | `string`                   | env `SBERT_RERANKER`               | HF model id for the cross-encoder (only loaded for `rerank`).                               |
| `device`          | `"cuda"` / `"cpu"`         | auto                                | Override the inference device.                                                              |
| `precision`       | `"fp32"` / `"fp16"` / `"bf16"` | `"fp32"`                       | Cast model weights.                                                                         |
| `normalize`       | `bool`                     | `true`                             | L2-normalize embeddings (recommended for cosine).                                           |
| `batch_size`      | `int`                      | `32`                               | Encoder/reranker batch size.                                                                |
| `top_k`           | `int`                      | `10`                               | Top-K for `rerank` / `search`.                                                              |
| `n_clusters`      | `int`                      | `8`                                | KMeans clusters for `cluster`.                                                              |
| `max_seq_length`  | `int`                      | model default                      | Override `model.max_seq_length`.                                                            |
| `prompt_query`    | `string`                   | auto from model name               | Prefix prepended to every query text before encoding.                                       |
| `prompt_passage`  | `string`                   | auto from model name               | Prefix prepended to every passage / corpus text before encoding.                            |

### Task-specific fields

- `embed` / `similarity` / `cluster`: `texts` (and `texts_b` for similarity pairs).
- `rerank`: `query` (string) or `queries` (string[]), and `candidates` (string[]).
- `search`: `query` (or `queries`), and either `corpus` (string[]) **or** `corpus_embeddings` (number[][]).

## Examples

### 1. Embed a batch of sentences

```json
{
  "input": {
    "tasks": ["embed"],
    "texts": [
      "The quick brown fox jumps over the lazy dog.",
      "Machine learning is a subfield of artificial intelligence.",
      "Paris is the capital of France."
    ],
    "model": "BAAI/bge-base-en-v1.5",
    "normalize": true
  }
}
```

Response: `outputs.embed.embeddings` is a `[3][dim]` array of floats.

### 2. Cosine similarity between two lists

```json
{
  "input": {
    "tasks": ["similarity"],
    "texts":   ["A man is eating bread.", "Someone plays guitar."],
    "texts_b": ["A man eats food.", "A guitarist performs.", "A car drives by."],
    "model": "sentence-transformers/all-MiniLM-L6-v2"
  }
}
```

Response: `outputs.similarity.matrix` is shape `[2][3]`.

### 3. Cross-encoder rerank

```json
{
  "input": {
    "tasks": ["rerank"],
    "query": "How does photosynthesis work in plants?",
    "candidates": [
      "Plants convert sunlight into glucose and oxygen.",
      "Quantum entanglement is a quantum phenomenon.",
      "Photosynthesis takes place in chloroplasts.",
      "The mitochondria is the powerhouse of the cell.",
      "Chlorophyll absorbs sunlight to drive photosynthesis."
    ],
    "reranker_model": "BAAI/bge-reranker-base",
    "top_k": 3
  }
}
```

Response: `outputs.rerank.ranking` is a list of `{index, score, text}` sorted by score desc.

### 4. Semantic search (top-K nearest)

```json
{
  "input": {
    "tasks": ["search"],
    "query": "renewable energy sources",
    "corpus": [
      "Solar panels convert sunlight into electricity.",
      "Wind turbines harvest kinetic energy from wind.",
      "Coal is a fossil fuel.",
      "Hydroelectric dams generate power from flowing water.",
      "Pizza is a popular Italian dish.",
      "Geothermal plants use heat from the Earth.",
      "Biomass energy comes from organic matter."
    ],
    "top_k": 3,
    "model": "BAAI/bge-base-en-v1.5"
  }
}
```

Reuse precomputed corpus embeddings across queries:

```json
{
  "input": {
    "tasks": ["search"],
    "queries": ["renewable energy", "machine learning basics"],
    "corpus_embeddings": [[0.01, -0.02, ...], [0.05, 0.03, ...], ...],
    "corpus": [
      "Solar panels convert sunlight into electricity.",
      "Wind turbines harvest kinetic energy from wind."
    ],
    "top_k": 5
  }
}
```

### 5. Cluster a set of texts

```json
{
  "input": {
    "tasks": ["cluster"],
    "texts": [
      "The cat sat on the mat.",
      "A dog chased the ball.",
      "Python is a programming language.",
      "Go is a compiled language from Google.",
      "Pizza is delicious.",
      "Sushi originated in Japan."
    ],
    "n_clusters": 3,
    "model": "sentence-transformers/all-MiniLM-L6-v2"
  }
}
```

Response: `outputs.cluster.labels` is `[n]`, `outputs.cluster.centers` is `[n_clusters][dim]`, and `outputs.cluster.clusters` groups indices per label.

### 6. Multi-task: search **then** rerank (in one call)

```json
{
  "input": {
    "tasks": ["search", "rerank"],
    "query": "How do neural networks learn from data?",
    "corpus": [
      "Neural networks learn through backpropagation.",
      "Gradient descent minimizes a loss function.",
      "Random forests are an ensemble method.",
      "Convolutional layers extract spatial features.",
      "SQL queries relational databases.",
      "Adam adapts learning rates per parameter.",
      "Decision trees split data along thresholds.",
      "Transformers use self-attention.",
      "Coffee originated in Ethiopia.",
      "Linear regression fits a line."
    ],
    "top_k": 5,
    "model": "BAAI/bge-base-en-v1.5",
    "reranker_model": "BAAI/bge-reranker-base"
  }
}
```

When `rerank` follows `search` and no `candidates` are provided, the handler uses the top-K corpus matches as candidates and stamps each result with the original `corpus_index` so you can map back to your source list.

## Output shape (single-task `embed` example)

```json
{
  "tasks": ["embed"],
  "model": "BAAI/bge-base-en-v1.5",
  "reranker_model": null,
  "device": "cuda",
  "precision": "fp32",
  "normalize": true,
  "batch_size": 32,
  "top_k": 10,
  "n_clusters": 8,
  "prompt_query": "Represent this sentence for searching relevant passages: ",
  "prompt_passage": "",
  "outputs": {
    "embed": {
      "embeddings": [[...], [...], [...]],
      "dim": 768,
      "count": 3
    }
  }
}
```

For multi-task requests, `outputs` contains one key per task (`embed`, `similarity`, `rerank`, `search`, `cluster`).

## Use cases

- **RAG (retrieval-augmented generation)** — `search` to gather relevant chunks, then `rerank` to refine before feeding into an LLM.
- **Semantic search** — host an index of corpus embeddings and query with `search` + precomputed `corpus_embeddings`.
- **Near-duplicate detection / dedup** — pairwise `similarity` between candidate clusters.
- **Topic discovery** — `cluster` over a document set and inspect centroids.
- **Re-ranking** — front a lexical retrieval system with the cross-encoder via `rerank`.
- **Cross-lingual retrieval** — set `model` to a multilingual encoder (e.g. `paraphrase-multilingual-MiniLM-L12-v2`).

## Local testing

`test_handler.py` mocks both `SentenceTransformer` and `CrossEncoder` via `sys.modules` injection, so the full handler can be exercised on a CPU with no models downloaded:

```
pip install -r requirements.txt   # only numpy + scikit-learn are strictly required for tests
python3 test_handler.py
```

You should see one `OK ...` line per test and a final `ALL TESTS PASSED`.

## Deployment

1. Build: `docker build -t runpod-sbert .`
2. Push to your registry or connect the repo to Runpod Hub.
3. Create a release on GitHub to trigger Hub ingestion. The default preset uses BGE; switch to **Fast MiniLM** for smaller / cheaper runs or **E5 Large** / **Multilingual mxbai** for higher-quality / multilingual workloads.

## Notes

- The encoder is cached per `(model, device, precision)`; cross-encoder is cached per `(model, device)`. The first request for a model pays the load cost; subsequent ones are warm.
- `normalize=true` is required for accurate cosine similarity; the handler always normalizes both sides when this is set.
- For BGE encoders, query prefixing (`"Represent this sentence for searching relevant passages: "`) is applied automatically to queries in `search` only. Passages stay un-prefixed by default.
- For E5 encoders, `"query: "` and `"passage: "` are applied automatically.
- Provide `corpus_embeddings` to skip re-encoding a static corpus across many queries.
- Cross-encoder scores are raw model outputs, not bounded to `[-1, 1]`. Use them only as relative rankings, not as calibrated similarities.
