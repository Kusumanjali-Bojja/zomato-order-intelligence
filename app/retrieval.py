
"""Reusable retrieval functions for Tasks D3, D4 and the support API."""

import re
from pathlib import Path
from functools import lru_cache

import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHROMA_PATH = PROJECT_ROOT / "chroma_store"
COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
RRF_TOP_N = 10


# --------------------------------------------------
# 2. LOAD EXISTING INDEX
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_index():

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    stored = collection.get(
        include=["documents", "embeddings", "metadatas"]
    )

    doc_ids = [
        metadata["doc_id"]
        for metadata in stored["metadatas"]
    ]

    documents = stored["documents"]
    embeddings = np.array(stored["embeddings"])

    assert len(doc_ids) == 18
    assert len(set(doc_ids)) == 18
    assert embeddings.shape == (18, 384)

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-6
    )

    return collection, doc_ids, documents, embeddings


# --------------------------------------------------
# 3. LAZY MODEL LOADING
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_embedding_model():

    return SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )


@lru_cache(maxsize=1)
def load_cross_encoder():

    return CrossEncoder(
        CROSS_ENCODER_NAME,
        max_length=512
    )


def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9]+",
        text.lower()
    )


@lru_cache(maxsize=1)
def load_bm25():

    _, _, documents, _ = load_index()

    tokenized_docs = [
        tokenize(doc)
        for doc in documents
    ]

    return BM25Okapi(tokenized_docs)


# --------------------------------------------------
# 4. DENSE RETRIEVAL
# --------------------------------------------------

def encode_question(question):

    model = load_embedding_model()

    return model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )


def dense_retrieve(question):

    _, doc_ids, _, embeddings = load_index()

    query_embedding = encode_question(question)

    scores = embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1]

    return [
        doc_ids[index]
        for index in ranked_indices[:RRF_TOP_N]
    ]


# --------------------------------------------------
# 5. BM25 RETRIEVAL
# --------------------------------------------------

def bm25_retrieve(question):

    _, doc_ids, _, _ = load_index()

    bm25 = load_bm25()

    tokens = tokenize(question)

    scores = bm25.get_scores(tokens)

    ranked_indices = np.argsort(scores)[::-1]

    positive_indices = [
        index
        for index in ranked_indices
        if scores[index] > 0
    ]

    return [
        doc_ids[index]
        for index in positive_indices[:RRF_TOP_N]
    ]

# --------------------------------------------------
# 6. HYBRID RRF
# --------------------------------------------------

def rrf_retrieve(question):

    dense_ranking = dense_retrieve(question)
    bm25_ranking = bm25_retrieve(question)

    rrf_scores = {}

    for ranking in [dense_ranking, bm25_ranking]:

        for rank, doc_id in enumerate(
            ranking,
            start=1
        ):

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (RRF_K + rank)
            )

    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    return ranked_ids[:RRF_TOP_N]


# --------------------------------------------------
# 7. CROSS-ENCODER RERANKING
# --------------------------------------------------

def cross_encoder_retrieve(question):

    _, doc_ids, documents, _ = load_index()

    candidates = rrf_retrieve(question)

    candidate_docs = {
        doc_id: documents[doc_ids.index(doc_id)]
        for doc_id in candidates
    }

    pairs = [
        (question, candidate_docs[doc_id])
        for doc_id in candidates
    ]

    cross_encoder = load_cross_encoder()

    scores = cross_encoder.predict(pairs)

    ranked_candidates = sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        doc_id
        for doc_id, score in ranked_candidates
    ]


# --------------------------------------------------
# 8. HELPERS FOR TASK D4
# --------------------------------------------------

def top_dense_similarity(question):

    collection, _, _, _ = load_index()

    query_embedding = encode_question(question)

    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=1
    )

    distance = result["distances"][0][0]

    return float(1.0 - distance)


def get_policy_text(doc_id):

    _, doc_ids, documents, _ = load_index()

    return documents[doc_ids.index(doc_id)]


# --------------------------------------------------
# 9. AVAILABLE RETRIEVERS
# --------------------------------------------------

METHODS = {
    "Dense": dense_retrieve,
    "BM25": bm25_retrieve,
    "Hybrid_RRF": rrf_retrieve,
    "Hybrid_CrossEncoder": cross_encoder_retrieve
}
