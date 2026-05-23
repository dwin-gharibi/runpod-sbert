import os
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required.") from e

try:
    import requests
except Exception:
    requests = None

try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    raise RuntimeError(
        "sentence-transformers is required. Ensure it's installed."
    ) from e

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

try:
    import torch
except Exception:
    torch = None




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return _to_py_scalar(obj)




_ENCODER_CACHE: Dict[Tuple[str, str, str], Any] = {}
_RERANKER_CACHE: Dict[Tuple[str, str], Any] = {}


def _resolve_device(device: Optional[str]) -> str:
    if device:
        return device
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def _apply_precision(model: Any, precision: str) -> Any:
    """Cast model dtype where supported."""
    if precision in ("fp16", "half") and torch is not None:
        try:
            model.half()
        except Exception:
            pass
    elif precision in ("bf16", "bfloat16") and torch is not None:
        try:
            model.to(dtype=torch.bfloat16)
        except Exception:
            pass
    return model


def get_encoder(
    model_name: str,
    device: Optional[str] = None,
    precision: str = "fp32",
    max_seq_length: Optional[int] = None,
) -> Any:
    """Cache and return a SentenceTransformer encoder."""
    dev = _resolve_device(device)
    key = (model_name, dev, precision or "fp32")
    model = _ENCODER_CACHE.get(key)
    if model is None:
        model = SentenceTransformer(model_name, device=dev)
        _apply_precision(model, precision or "fp32")
        _ENCODER_CACHE[key] = model
    if max_seq_length is not None:
        try:
            model.max_seq_length = int(max_seq_length)
        except Exception:
            pass
    return model


def get_reranker(
    model_name: str,
    device: Optional[str] = None,
) -> Any:
    """Cache and return a CrossEncoder reranker."""
    if CrossEncoder is None:
        raise RuntimeError(
            "CrossEncoder unavailable. Install sentence-transformers>=2.7."
        )
    dev = _resolve_device(device)
    key = (model_name, dev)
    model = _RERANKER_CACHE.get(key)
    if model is None:
        model = CrossEncoder(model_name, device=dev)
        _RERANKER_CACHE[key] = model
    return model




def _as_np(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr


def normalize_rows(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize each row of a 2D array."""
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr) + eps)
        return arr / n
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return arr / norms


def cosine_similarity(
    a: np.ndarray, b: np.ndarray, already_normalized: bool = False
) -> np.ndarray:
    """Return cosine similarity matrix of shape (len(a), len(b))."""
    a = _as_np(a)
    b = _as_np(b)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if not already_normalized:
        a = normalize_rows(a)
        b = normalize_rows(b)
    return a @ b.T


def top_k_indices(
    scores: np.ndarray, k: int, descending: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores) for top-K entries in a 1D score vector."""
    scores = _as_np(scores).reshape(-1)
    n = scores.shape[0]
    k = max(0, min(int(k), n))
    if k == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    if descending:
        if k >= n:
            idx = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            idx = part[np.argsort(-scores[part])]
    else:
        if k >= n:
            idx = np.argsort(scores)
        else:
            part = np.argpartition(scores, k - 1)[:k]
            idx = part[np.argsort(scores[part])]
    return idx.astype(np.int64), scores[idx].astype(np.float32)




def _apply_prefix(items: List[str], prefix: Optional[str]) -> List[str]:
    if not prefix:
        return items
    return [f"{prefix}{t}" if isinstance(t, str) else str(t) for t in items]


def _default_query_prefix(model_name: str, explicit: Optional[str]) -> str:
    """If user didn't pass an explicit prefix, infer one from model name."""
    if explicit is not None:
        return explicit
    m = (model_name or "").lower()
    if "bge" in m and "reranker" not in m:
        return "Represent this sentence for searching relevant passages: "
    if "e5" in m:
        return "query: "
    return ""


def _default_passage_prefix(model_name: str, explicit: Optional[str]) -> str:
    if explicit is not None:
        return explicit
    m = (model_name or "").lower()
    if "e5" in m:
        return "passage: "
    return ""




def encode_texts(
    encoder: Any,
    texts: List[str],
    batch_size: int = 32,
    normalize: bool = True,
    prefix: Optional[str] = None,
    convert_to_numpy: bool = True,
) -> np.ndarray:
    """Encode a list of texts to embeddings."""
    if not isinstance(texts, list):
        texts = list(texts)
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    prepared = _apply_prefix(texts, prefix)
    embs = encoder.encode(
        prepared,
        batch_size=int(batch_size),
        normalize_embeddings=bool(normalize),
        convert_to_numpy=convert_to_numpy,
        show_progress_bar=False,
    )
    arr = _as_np(embs)
    return arr


def _materialize_corpus_embeddings(
    encoder: Any,
    corpus: Optional[List[str]],
    precomputed: Optional[Any],
    batch_size: int,
    normalize: bool,
    passage_prefix: Optional[str],
) -> Tuple[np.ndarray, Optional[List[str]]]:
    if precomputed is not None:
        arr = _as_np(precomputed)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if normalize:
            arr = normalize_rows(arr)
        return arr, corpus
    if not corpus:
        return np.zeros((0, 0), dtype=np.float32), []
    arr = encode_texts(
        encoder,
        list(corpus),
        batch_size=batch_size,
        normalize=normalize,
        prefix=passage_prefix,
    )
    return arr, list(corpus)




_VALID_TASKS = {"embed", "similarity", "rerank", "search", "cluster"}


def task_embed(
    encoder: Any,
    texts: List[str],
    batch_size: int,
    normalize: bool,
    prefix: Optional[str],
) -> Dict[str, Any]:
    if not texts:
        return {"embeddings": [], "dim": 0, "count": 0}
    embs = encode_texts(
        encoder, texts, batch_size=batch_size, normalize=normalize, prefix=prefix
    )
    return {
        "embeddings": embs.tolist(),
        "dim": int(embs.shape[1]) if embs.ndim == 2 else 0,
        "count": int(embs.shape[0]) if embs.ndim >= 1 else 0,
    }


def task_similarity(
    encoder: Any,
    texts: List[str],
    texts_b: Optional[List[str]],
    batch_size: int,
    normalize: bool,
    prefix_a: Optional[str],
    prefix_b: Optional[str],
    return_embeddings: bool = False,
) -> Dict[str, Any]:
    if not texts:
        return {"matrix": [], "shape": [0, 0]}
    emb_a = encode_texts(
        encoder, texts, batch_size=batch_size, normalize=normalize, prefix=prefix_a
    )
    if texts_b is None:
        emb_b = emb_a
        b_count = len(texts)
    else:
        emb_b = encode_texts(
            encoder,
            list(texts_b),
            batch_size=batch_size,
            normalize=normalize,
            prefix=prefix_b,
        )
        b_count = len(texts_b)
    matrix = cosine_similarity(emb_a, emb_b, already_normalized=bool(normalize))
    out: Dict[str, Any] = {
        "matrix": matrix.tolist(),
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
    }
    if return_embeddings:
        out["embeddings_a"] = emb_a.tolist()
        out["embeddings_b"] = emb_b.tolist()
    return out


def task_rerank(
    reranker: Any,
    query: Union[str, List[str]],
    candidates: List[str],
    top_k: int,
    batch_size: int,
) -> Dict[str, Any]:
    """Cross-encoder rerank. If query is a list, return one ranking per query."""
    if isinstance(query, list):
        queries = query
    else:
        queries = [query]
    out_per_query: List[Dict[str, Any]] = []
    for q in queries:
        pairs = [[q, c] for c in candidates]
        if not pairs:
            out_per_query.append({"query": q, "ranking": []})
            continue
        scores = reranker.predict(pairs, batch_size=int(batch_size))
        scores = _as_np(scores).reshape(-1)
        idx, top_scores = top_k_indices(scores, top_k or len(candidates))
        ranking = [
            {
                "index": int(i),
                "score": float(s),
                "text": candidates[int(i)] if int(i) < len(candidates) else None,
            }
            for i, s in zip(idx.tolist(), top_scores.tolist())
        ]
        out_per_query.append({"query": q, "ranking": ranking})
    if not isinstance(query, list):
        return out_per_query[0]
    return {"queries": queries, "results": out_per_query}


def task_search(
    encoder: Any,
    queries: List[str],
    corpus: Optional[List[str]],
    corpus_embeddings: Optional[Any],
    top_k: int,
    batch_size: int,
    normalize: bool,
    query_prefix: Optional[str],
    passage_prefix: Optional[str],
) -> Dict[str, Any]:
    if not queries:
        return {"results": [], "top_k": top_k}
    corpus_arr, corpus_texts = _materialize_corpus_embeddings(
        encoder, corpus, corpus_embeddings, batch_size, normalize, passage_prefix
    )
    if corpus_arr.size == 0:
        return {
            "results": [{"query": q, "matches": []} for q in queries],
            "top_k": top_k,
        }
    q_emb = encode_texts(
        encoder,
        list(queries),
        batch_size=batch_size,
        normalize=normalize,
        prefix=query_prefix,
    )
    sim = cosine_similarity(q_emb, corpus_arr, already_normalized=bool(normalize))
    results: List[Dict[str, Any]] = []
    for i, q in enumerate(queries):
        idx, scores = top_k_indices(sim[i], top_k)
        matches = [
            {
                "index": int(j),
                "score": float(s),
                "text": (
                    corpus_texts[int(j)]
                    if corpus_texts is not None and int(j) < len(corpus_texts)
                    else None
                ),
            }
            for j, s in zip(idx.tolist(), scores.tolist())
        ]
        results.append({"query": q, "matches": matches})
    return {"results": results, "top_k": int(top_k)}


def task_cluster(
    encoder: Any,
    texts: List[str],
    n_clusters: int,
    batch_size: int,
    normalize: bool,
    prefix: Optional[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    if KMeans is None:
        return {
            "error": "scikit-learn (KMeans) not installed.",
            "labels": [],
            "centers": [],
        }
    if not texts:
        return {"labels": [], "centers": [], "n_clusters": 0}
    embs = encode_texts(
        encoder, texts, batch_size=batch_size, normalize=normalize, prefix=prefix
    )
    n = embs.shape[0]
    k = max(1, min(int(n_clusters), n))
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(embs)
    centers = km.cluster_centers_
    clusters: Dict[int, List[int]] = {}
    for i, lab in enumerate(labels.tolist()):
        clusters.setdefault(int(lab), []).append(int(i))
    return {
        "labels": labels.tolist(),
        "centers": centers.tolist(),
        "n_clusters": int(k),
        "clusters": {str(k_): v for k_, v in sorted(clusters.items())},
    }




def _list_or_str(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    if isinstance(x, list):
        return [str(t) for t in x]
    return [str(x)]


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    tasks = inp.get("tasks") or ["embed"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad = [t for t in tasks if t not in _VALID_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid: {sorted(_VALID_TASKS)}"
        }

    model_name = inp.get("model") or os.getenv(
        "SBERT_MODEL", "BAAI/bge-base-en-v1.5"
    )
    reranker_name = inp.get("reranker_model") or os.getenv(
        "SBERT_RERANKER", "BAAI/bge-reranker-base"
    )
    device = inp.get("device")
    precision = inp.get("precision", "fp32")
    max_seq_length = inp.get("max_seq_length")

    normalize = bool(inp.get("normalize", True))
    batch_size = int(inp.get("batch_size", 32))
    top_k = int(inp.get("top_k", 10))
    n_clusters = int(inp.get("n_clusters", 8))

    explicit_query_prefix = inp.get("prompt_query")
    explicit_passage_prefix = inp.get("prompt_passage")
    query_prefix = _default_query_prefix(model_name, explicit_query_prefix)
    passage_prefix = _default_passage_prefix(model_name, explicit_passage_prefix)

    needs_encoder = any(
        t in tasks for t in ("embed", "similarity", "search", "cluster")
    )
    needs_reranker = "rerank" in tasks

    encoder = None
    if needs_encoder:
        try:
            encoder = get_encoder(
                model_name=model_name,
                device=device,
                precision=precision,
                max_seq_length=max_seq_length,
            )
        except Exception as e:
            return {"error": f"failed to load encoder '{model_name}': {e}"}

    reranker = None
    if needs_reranker:
        try:
            reranker = get_reranker(model_name=reranker_name, device=device)
        except Exception as e:
            return {"error": f"failed to load reranker '{reranker_name}': {e}"}

    texts = _list_or_str(inp.get("texts"))
    texts_b = inp.get("texts_b")
    if texts_b is not None:
        texts_b = _list_or_str(texts_b)
    query = inp.get("query")
    queries = inp.get("queries")
    if queries is None and query is not None:
        queries = _list_or_str(query)
    elif queries is not None:
        queries = _list_or_str(queries)
    candidates = _list_or_str(inp.get("candidates"))
    corpus = inp.get("corpus")
    if corpus is not None:
        corpus = _list_or_str(corpus)
    corpus_embeddings = inp.get("corpus_embeddings")

    outputs: Dict[str, Any] = {}
    warnings: List[str] = []

    if "embed" in tasks:
        try:
            outputs["embed"] = task_embed(
                encoder, texts, batch_size, normalize, passage_prefix or None
            )
        except Exception as e:
            outputs["embed"] = {"error": str(e)}

    if "similarity" in tasks:
        try:
            outputs["similarity"] = task_similarity(
                encoder,
                texts,
                texts_b,
                batch_size,
                normalize,
                passage_prefix or None,
                passage_prefix or None,
            )
        except Exception as e:
            outputs["similarity"] = {"error": str(e)}

    search_results: Optional[Dict[str, Any]] = None
    if "search" in tasks:
        try:
            search_results = task_search(
                encoder,
                queries or [],
                corpus,
                corpus_embeddings,
                top_k,
                batch_size,
                normalize,
                query_prefix or None,
                passage_prefix or None,
            )
            outputs["search"] = search_results
        except Exception as e:
            outputs["search"] = {"error": str(e)}

    if "rerank" in tasks:
        try:
            if (
                search_results is not None
                and (not candidates)
                and search_results.get("results")
            ):
                chained: List[Dict[str, Any]] = []
                for entry in search_results["results"]:
                    q = entry["query"]
                    cand_texts = [m["text"] for m in entry["matches"] if m.get("text") is not None]
                    if not cand_texts:
                        chained.append({"query": q, "ranking": []})
                        continue
                    sub = task_rerank(reranker, q, cand_texts, top_k, batch_size)
                    src_indices = [m["index"] for m in entry["matches"]]
                    if isinstance(sub, dict) and "ranking" in sub:
                        for r in sub["ranking"]:
                            ci = r.get("index")
                            if isinstance(ci, int) and 0 <= ci < len(src_indices):
                                r["corpus_index"] = int(src_indices[ci])
                    chained.append(sub)
                outputs["rerank"] = {"queries": [c.get("query") for c in chained], "results": chained}
            else:
                if not queries and not query:
                    raise ValueError(
                        "rerank requires 'query' (or 'queries') and 'candidates'"
                    )
                q_for_rerank = query if query is not None else queries
                outputs["rerank"] = task_rerank(
                    reranker, q_for_rerank, candidates, top_k, batch_size
                )
        except Exception as e:
            outputs["rerank"] = {"error": str(e)}

    if "cluster" in tasks:
        try:
            outputs["cluster"] = task_cluster(
                encoder,
                texts,
                n_clusters,
                batch_size,
                normalize,
                passage_prefix or None,
            )
        except Exception as e:
            outputs["cluster"] = {"error": str(e)}

    response: Dict[str, Any] = {
        "tasks": tasks,
        "model": model_name,
        "reranker_model": reranker_name if needs_reranker else None,
        "device": _resolve_device(device),
        "precision": precision,
        "normalize": normalize,
        "batch_size": batch_size,
        "top_k": top_k,
        "n_clusters": n_clusters,
        "prompt_query": query_prefix,
        "prompt_passage": passage_prefix,
        "outputs": outputs,
    }
    if warnings:
        response["warnings"] = warnings
    return json_safe(response)


if __name__ == "__main__":
    if runpod is not None:
        runpod.serverless.start({"handler": handler})
