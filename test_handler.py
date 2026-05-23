"""CPU-runnable tests for the runpod-sbert handler.

Mocks `sentence_transformers.SentenceTransformer` and `CrossEncoder` via
sys.modules injection so the handler can be imported without GPU or any
real models downloaded. The fake encoder hashes text deterministically
to a fixed-dim vector, which gives stable cosine similarities for asserts.
"""
import hashlib
import os
import sys
import types

import numpy as np


_FAKE_DIM = 32


def _hash_to_vec(text: str, dim: int = _FAKE_DIM) -> np.ndarray:
    """Deterministic, content-sensitive embedding via repeated SHA-256."""
    text = str(text or "")
    out = np.zeros(dim, dtype=np.float32)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    chunk = 0
    for i in range(dim):
        if chunk >= len(digest):
            digest = hashlib.sha256(digest + bytes([i % 251])).digest()
            chunk = 0
        out[i] = (digest[chunk] / 127.5) - 1.0
        chunk += 1
    tokens = [t for t in text.lower().split() if t]
    for j, tok in enumerate(tokens[:dim]):
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        out[j % dim] += (h[0] / 127.5) - 1.0
    return out


class _FakeSentenceTransformer:
    def __init__(self, model_name, device="cpu", **kwargs):
        self.model_name = model_name
        self.device = device
        self.max_seq_length = 512

    def encode(
        self,
        texts,
        batch_size=32,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False,
        **kwargs,
    ):
        if isinstance(texts, str):
            texts = [texts]
        arr = np.stack([_hash_to_vec(t) for t in texts]).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-12)
        return arr

    def half(self):
        return self

    def to(self, *args, **kwargs):
        return self


class _FakeCrossEncoder:
    def __init__(self, model_name, device="cpu", **kwargs):
        self.model_name = model_name
        self.device = device

    def predict(self, pairs, batch_size=32, **kwargs):
        scores = []
        for q, c in pairs:
            v1 = _hash_to_vec(q)
            v2 = _hash_to_vec(c)
            n1 = float(np.linalg.norm(v1) + 1e-12)
            n2 = float(np.linalg.norm(v2) + 1e-12)
            scores.append(float(np.dot(v1, v2) / (n1 * n2)))
        return np.asarray(scores, dtype=np.float32)


_fake_st = types.ModuleType("sentence_transformers")
_fake_st.SentenceTransformer = _FakeSentenceTransformer
_fake_st.CrossEncoder = _FakeCrossEncoder
sys.modules["sentence_transformers"] = _fake_st

sys.modules.pop("runpod", None)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import handler




def _expect_close(actual, expected, tol=1e-4, label=""):
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(
            f"[{label}] expected ~{expected}, got {actual} (tol={tol})"
        )


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)




def test_cosine_similarity_helper():
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    sim = handler.cosine_similarity(a, b)
    _expect_close(sim[0, 0], 1.0, label="cos_a0_b0")
    _expect_close(sim[0, 1], 1.0 / np.sqrt(2), label="cos_a0_b1")
    _expect_close(sim[1, 0], 0.0, label="cos_a1_b0")
    _expect_close(sim[1, 1], 1.0 / np.sqrt(2), label="cos_a1_b1")
    sim2 = handler.cosine_similarity(
        np.array([1.0, 0.0]), np.array([0.0, 1.0])
    )
    _expect_close(sim2[0, 0], 0.0, label="cos_1d")
    print("OK cosine_similarity_helper")


def test_top_k_indices_helper():
    scores = np.array([0.1, 0.9, 0.5, 0.3, 0.7], dtype=np.float32)
    idx, top = handler.top_k_indices(scores, 3)
    _assert(list(idx) == [1, 4, 2], f"top3 desc indices wrong: {idx}")
    _assert(
        np.allclose(top, [0.9, 0.7, 0.5]), f"top3 desc scores wrong: {top}"
    )
    idx_all, _ = handler.top_k_indices(scores, 99)
    _assert(len(idx_all) == 5, "top_k > n should return all")
    idx0, _ = handler.top_k_indices(scores, 0)
    _assert(len(idx0) == 0, "top_k = 0 should return empty")
    print("OK top_k_indices_helper")


def test_normalize_rows():
    arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    norm = handler.normalize_rows(arr)
    _expect_close(np.linalg.norm(norm[0]), 1.0, label="norm_row0")
    _assert(np.linalg.norm(norm[1]) < 1.0, "zero row should not explode")
    print("OK normalize_rows")


def test_kmeans_stub():
    if handler.KMeans is None:
        print("SKIP kmeans_stub (sklearn unavailable)")
        return
    out = handler.task_cluster(
        encoder=_FakeSentenceTransformer("fake"),
        texts=["a b c", "a b d", "x y z", "x y w", "p q r", "p q s"],
        n_clusters=3,
        batch_size=8,
        normalize=True,
        prefix=None,
    )
    _assert("labels" in out and len(out["labels"]) == 6, "labels length wrong")
    _assert(out["n_clusters"] == 3, "n_clusters not honored")
    _assert(len(out["centers"]) == 3, "should have 3 centers")
    _assert(
        len(set(out["labels"])) <= 3, "more distinct labels than clusters"
    )
    print("OK kmeans_stub")


def test_input_dispatcher_list_or_str():
    _assert(handler._list_or_str(None) == [], "None -> []")
    _assert(handler._list_or_str("hi") == ["hi"], "str -> [str]")
    _assert(handler._list_or_str(["a", "b"]) == ["a", "b"], "list passthrough")
    _assert(handler._list_or_str(42) == ["42"], "int -> [str]")
    print("OK input_dispatcher_list_or_str")


def test_prefix_inference():
    p = handler._default_query_prefix("BAAI/bge-base-en-v1.5", None)
    _assert("relevant passages" in p.lower(), f"bge prefix missing: {p!r}")
    pp = handler._default_passage_prefix("BAAI/bge-base-en-v1.5", None)
    _assert(pp == "", "bge passage prefix should be empty")
    p2 = handler._default_query_prefix("intfloat/e5-large-v2", None)
    _assert(p2 == "query: ", f"e5 query prefix wrong: {p2!r}")
    pp2 = handler._default_passage_prefix("intfloat/e5-large-v2", None)
    _assert(pp2 == "passage: ", f"e5 passage prefix wrong: {pp2!r}")
    _assert(
        handler._default_query_prefix(
            "sentence-transformers/all-MiniLM-L6-v2", None
        )
        == "",
        "minilm query prefix should be empty",
    )
    _assert(
        handler._default_query_prefix("BAAI/bge-base-en-v1.5", "QUERY: ")
        == "QUERY: ",
        "explicit override ignored",
    )
    print("OK prefix_inference")




def test_e2e_embed():
    event = {
        "input": {
            "tasks": ["embed"],
            "texts": ["hello world", "foo bar baz", "third sentence here"],
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "batch_size": 4,
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"handler errored: {out.get('error')}")
    emb = out["outputs"]["embed"]
    _assert(emb["count"] == 3, f"count wrong: {emb}")
    _assert(emb["dim"] == _FAKE_DIM, f"dim wrong: {emb['dim']}")
    _assert(len(emb["embeddings"]) == 3, "embedding rows wrong")
    _assert(
        all(len(row) == _FAKE_DIM for row in emb["embeddings"]),
        "embedding row widths inconsistent",
    )
    norms = [float(np.linalg.norm(np.array(r))) for r in emb["embeddings"]]
    for n in norms:
        _expect_close(n, 1.0, tol=1e-3, label="emb_row_norm")
    print("OK e2e_embed")


def test_e2e_similarity_self_and_pair():
    event = {
        "input": {
            "tasks": ["similarity"],
            "texts": ["alpha beta", "gamma delta", "epsilon zeta"],
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"sim self error: {out.get('error')}")
    sim = out["outputs"]["similarity"]
    _assert(sim["shape"] == [3, 3], f"self shape wrong: {sim['shape']}")
    for i in range(3):
        _expect_close(sim["matrix"][i][i], 1.0, tol=1e-3, label=f"diag_{i}")

    event2 = {
        "input": {
            "tasks": ["similarity"],
            "texts": ["x y z", "a b c"],
            "texts_b": ["x y z", "different"],
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        }
    }
    out2 = handler.handler(event2)
    sim2 = out2["outputs"]["similarity"]
    _assert(sim2["shape"] == [2, 2], f"pair shape wrong: {sim2['shape']}")
    _expect_close(sim2["matrix"][0][0], 1.0, tol=1e-3, label="pair_eq")
    print("OK e2e_similarity_self_and_pair")


def test_e2e_rerank():
    event = {
        "input": {
            "tasks": ["rerank"],
            "query": "neural networks training",
            "candidates": [
                "neural networks training works via backprop",
                "pasta is delicious italian food",
                "training deep networks needs gradient descent",
                "the cat sat on the mat",
            ],
            "top_k": 3,
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"rerank err: {out.get('error')}")
    rk = out["outputs"]["rerank"]
    _assert("ranking" in rk, f"single-query rerank missing ranking: {rk}")
    _assert(len(rk["ranking"]) == 3, "top_k=3 not honored")
    scores = [r["score"] for r in rk["ranking"]]
    _assert(
        all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
        f"rerank scores not descending: {scores}",
    )
    for r in rk["ranking"]:
        _assert("index" in r and "text" in r, "rerank entry missing fields")
    print("OK e2e_rerank")


def test_e2e_search():
    event = {
        "input": {
            "tasks": ["search"],
            "query": "renewable energy",
            "corpus": [
                "solar power from sunlight",
                "wind energy from turbines",
                "fossil fuels release carbon",
                "geothermal heat from earth",
                "nuclear fission produces energy",
                "pizza recipes from italy",
                "movie reviews and ratings",
                "hydroelectric dams generate power",
                "biomass and organic energy",
                "stock market analysis tips",
            ],
            "top_k": 3,
            "model": "BAAI/bge-base-en-v1.5",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"search err: {out.get('error')}")
    s = out["outputs"]["search"]
    _assert(s["top_k"] == 3, "top_k not echoed")
    _assert(len(s["results"]) == 1, "expected 1 query result block")
    matches = s["results"][0]["matches"]
    _assert(len(matches) == 3, f"expected 3 matches, got {len(matches)}")
    msc = [m["score"] for m in matches]
    _assert(
        all(msc[i] >= msc[i + 1] for i in range(len(msc) - 1)),
        f"search scores not descending: {msc}",
    )
    for m in matches:
        _assert(
            "index" in m and "text" in m and "score" in m,
            "match entry missing fields",
        )
    print("OK e2e_search")


def test_e2e_cluster():
    if handler.KMeans is None:
        print("SKIP e2e_cluster (sklearn unavailable)")
        return
    event = {
        "input": {
            "tasks": ["cluster"],
            "texts": [
                "cats and kittens",
                "feline pets are friendly",
                "dogs and puppies",
                "canine companions are loyal",
                "python programming language",
                "go programming basics",
                "javascript programming language",
                "rust programming basics",
                "pizza pasta italian",
                "sushi ramen japanese",
                "tacos burritos mexican",
                "pad thai pho thai vietnamese",
            ],
            "n_clusters": 3,
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"cluster err: {out.get('error')}")
    c = out["outputs"]["cluster"]
    _assert(c["n_clusters"] == 3, "n_clusters not honored")
    _assert(len(c["labels"]) == 12, "labels length wrong")
    _assert(len(c["centers"]) == 3, "should have 3 centers")
    _assert(
        all(0 <= lab < 3 for lab in c["labels"]), f"labels out of range: {c['labels']}"
    )
    print("OK e2e_cluster")


def test_e2e_multi_task_chain_search_rerank():
    event = {
        "input": {
            "tasks": ["search", "rerank"],
            "query": "How do neural networks learn?",
            "corpus": [
                "Neural networks learn through backpropagation.",
                "The capital of France is Paris.",
                "Gradient descent updates model weights.",
                "Photosynthesis happens in plant cells.",
                "Loss functions measure prediction error.",
                "Bananas are yellow and curved.",
                "Adam optimizer adapts learning rates.",
                "Mount Everest is the tallest mountain.",
            ],
            "top_k": 4,
            "model": "BAAI/bge-base-en-v1.5",
            "reranker_model": "BAAI/bge-reranker-base",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"chain err: {out.get('error')}")
    _assert("search" in out["outputs"], "search missing from chained outputs")
    _assert("rerank" in out["outputs"], "rerank missing from chained outputs")
    rr = out["outputs"]["rerank"]
    _assert("results" in rr, f"chained rerank missing results: {rr}")
    _assert(len(rr["results"]) == 1, "expected 1 query's rerank block")
    ranking = rr["results"][0]["ranking"]
    _assert(len(ranking) <= 4, "chained rerank should respect top_k=4")
    for r in ranking:
        _assert(
            "corpus_index" in r,
            f"chained rerank entry missing corpus_index: {r}",
        )
    print("OK e2e_multi_task_chain_search_rerank")


def test_e2e_bad_task_returns_error():
    out = handler.handler({"input": {"tasks": ["bogus"], "texts": ["x"]}})
    _assert(
        "error" in out and "Unknown task" in out["error"],
        f"expected unknown task error, got {out}",
    )
    print("OK e2e_bad_task_returns_error")


def test_e2e_empty_inputs():
    out = handler.handler(
        {"input": {"tasks": ["embed"], "texts": [], "model": "x"}}
    )
    _assert("error" not in out, f"empty embed error: {out.get('error')}")
    _assert(out["outputs"]["embed"]["count"] == 0, "empty count wrong")
    print("OK e2e_empty_inputs")


def test_e2e_search_with_queries_list():
    event = {
        "input": {
            "tasks": ["search"],
            "queries": ["a question about cats", "a question about dogs"],
            "corpus": [
                "felines purr softly",
                "canines wag tails",
                "fish swim in water",
                "birds fly in sky",
            ],
            "top_k": 2,
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        }
    }
    out = handler.handler(event)
    _assert("error" not in out, f"multi-query err: {out.get('error')}")
    s = out["outputs"]["search"]
    _assert(len(s["results"]) == 2, "expected 2 query result blocks")
    for block in s["results"]:
        _assert(len(block["matches"]) == 2, "top_k=2 per query")
    print("OK e2e_search_with_queries_list")




def main():
    tests = [
        test_cosine_similarity_helper,
        test_top_k_indices_helper,
        test_normalize_rows,
        test_kmeans_stub,
        test_input_dispatcher_list_or_str,
        test_prefix_inference,
        test_e2e_embed,
        test_e2e_similarity_self_and_pair,
        test_e2e_rerank,
        test_e2e_search,
        test_e2e_cluster,
        test_e2e_multi_task_chain_search_rerank,
        test_e2e_bad_task_returns_error,
        test_e2e_empty_inputs,
        test_e2e_search_with_queries_list,
    ]
    for t in tests:
        t()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
