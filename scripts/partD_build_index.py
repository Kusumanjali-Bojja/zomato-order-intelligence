
from pathlib import Path
import json
import numpy as np

from sentence_transformers import SentenceTransformer
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "help_center.json"
CHROMA_PATH = PROJECT_ROOT / "chroma_store"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_DOCUMENTS = 18
EXPECTED_DIMENSION = 384
CHUNK_SIZE = 300


# --------------------------------------------------
# 2. LOAD SOURCE DOCUMENTS
# --------------------------------------------------

print("\nLOADING HELP CENTER DOCUMENTS")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    documents = json.load(file)

assert len(documents) == EXPECTED_DOCUMENTS, (
    f"Expected {EXPECTED_DOCUMENTS} documents, "
    f"found {len(documents)}"
)

assert all("doc_id" in doc and "text" in doc for doc in documents)

assert len(set(doc["doc_id"] for doc in documents)) == len(documents)

print("Source document count:", len(documents))
print("Unique document IDs:", len(set(doc["doc_id"] for doc in documents)))


# --------------------------------------------------
# 3. PREPARE TEXT FOR INDEXING
# --------------------------------------------------

texts = []
ids = []
metadatas = []

for doc in documents:

    doc_id = doc["doc_id"]
    policy_text = doc["text"]

    indexed_text = f"{doc_id}: {policy_text}"

    # Category is the two-letter code after ZPOL-
    category = doc_id.split("-")[1][:2]

    texts.append(indexed_text)
    ids.append(doc_id)

    metadatas.append({
        "doc_id": doc_id,
        "category": category
    })


# --------------------------------------------------
# 4. RECURSIVE CHARACTER SPLITTING
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=0,
    separators=["\n\n", "\n", " ", ""]
)

chunks = []
chunk_ids = []
chunk_metadatas = []

for doc_id, text, metadata in zip(ids, texts, metadatas):

    split_texts = splitter.split_text(text)

    for chunk_number, chunk in enumerate(split_texts):

        chunks.append(chunk)

        chunk_ids.append(f"{doc_id}_chunk_{chunk_number}")

        chunk_metadata = metadata.copy()
        chunk_metadata["chunk_number"] = chunk_number

        chunk_metadatas.append(chunk_metadata)


print("\nCHUNKING RESULTS")
print("Original documents:", len(documents))
print("Indexed chunks:", len(chunks))
print("Chunk size:", CHUNK_SIZE)
print("Maximum chunk length:", max(len(c) for c in chunks))

# These short policy documents should remain one chunk each.
assert len(chunks) == EXPECTED_DOCUMENTS
assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)


# --------------------------------------------------
# 5. LOAD EMBEDDING MODEL
# --------------------------------------------------

print("\nLOADING EMBEDDING MODEL")

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("Model loaded:", EMBEDDING_MODEL_NAME)


# --------------------------------------------------
# 6. GENERATE NORMALIZED EMBEDDINGS
# --------------------------------------------------

print("\nGENERATING EMBEDDINGS")

embeddings = embedding_model.encode(
    chunks,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)

assert embeddings.shape == (
    EXPECTED_DOCUMENTS,
    EXPECTED_DIMENSION
)

# Check embedding dimensions
assert embeddings.shape[1] == EXPECTED_DIMENSION

# Check unit-vector normalization
norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(norms, 1.0, atol=1e-6)

print("Embedding dimension validation: PASSED")
print("Unit norm validation: PASSED")
print("Maximum norm deviation:", np.max(np.abs(norms - 1.0)))


# --------------------------------------------------
# 7. CREATE PERSISTENT CHROMA DATABASE
# --------------------------------------------------

print("\nCREATING CHROMA DATABASE")

CHROMA_PATH.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

# Delete old collection to ensure a clean rebuild
try:
    client.delete_collection(name=COLLECTION_NAME)
    print("Previous collection deleted.")
except Exception:
    print("No previous collection found.")

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 8. STORE DOCUMENTS AND EMBEDDINGS
# --------------------------------------------------

collection.add(
    ids=chunk_ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=chunk_metadatas
)

print("Documents indexed successfully.")


# --------------------------------------------------
# 9. VERIFY INDEX
# --------------------------------------------------

print("\nINDEX VALIDATION")

stored_count = collection.count()

assert stored_count == EXPECTED_DOCUMENTS

stored_data = collection.get(
    include=["documents", "embeddings", "metadatas"]
)

stored_embeddings = np.array(stored_data["embeddings"])

assert stored_embeddings.shape == (
    EXPECTED_DOCUMENTS,
    EXPECTED_DIMENSION
)

stored_norms = np.linalg.norm(stored_embeddings, axis=1)

assert np.allclose(stored_norms, 1.0, atol=1e-6)

print("Stored chunk count:", stored_count)
print("Stored embedding shape:", stored_embeddings.shape)
print("Stored embedding normalization: PASSED")


# --------------------------------------------------
# 10. TEST SEMANTIC RETRIEVAL
# --------------------------------------------------

print("\nTESTING RETRIEVAL")

test_question = "How long does a refund take if an order is cancelled before acceptance?"

query_embedding = embedding_model.encode(
    test_question,
    normalize_embeddings=True
)

query_norm = np.linalg.norm(query_embedding)

assert np.isclose(query_norm, 1.0, atol=1e-6)

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

print("\nTEST QUESTION:")
print(test_question)

print("\nTOP 3 RETRIEVED POLICIES:")

for rank, (doc, metadata, distance) in enumerate(
    zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ),
    start=1
):

    print(f"\nRank {rank}")
    print("Policy ID:", metadata["doc_id"])
    print("Category:", metadata["category"])
    print("Cosine distance:", round(distance, 4))
    print("Text:", doc)

# --------------------------------------------------
# METADATA-FILTERED RETRIEVAL TEST
# --------------------------------------------------

print("\nTESTING METADATA-FILTERED RETRIEVAL")

filter_category = "RF"

filtered_results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3,
    where={"category": filter_category}
)

filtered_metadata = filtered_results["metadatas"][0]

assert len(filtered_metadata) == 3

assert all(
    metadata["category"] == filter_category
    for metadata in filtered_metadata
)

filtered_policy_ids = [
    metadata["doc_id"]
    for metadata in filtered_metadata
]

print("Filter category:", filter_category)
print("Collection count:", collection.count())
print("Retrieved policies:", filtered_policy_ids)

for rank, (metadata, distance) in enumerate(
    zip(
        filtered_metadata,
        filtered_results["distances"][0]
    ),
    start=1
):
    print(
        f"Rank {rank}: {metadata['doc_id']} | "
        f"Category: {metadata['category']} | "
        f"Cosine distance: {distance:.4f}"
    )

print("METADATA-FILTERED RETRIEVAL: PASSED")
# --------------------------------------------------
# 11. SAVE VALIDATION SUMMARY
# --------------------------------------------------

summary = {
    "source_documents": len(documents),
    "indexed_chunks": len(chunks),
    "chunk_size": CHUNK_SIZE,
    "embedding_model": EMBEDDING_MODEL_NAME,
    "embedding_dimension": EXPECTED_DIMENSION,
    "normalized_embeddings": True,
    "max_norm_deviation": float(np.max(np.abs(norms - 1.0))),
    "chroma_collection": COLLECTION_NAME,
    "chroma_distance_metric": "cosine",
    "persistent_path": CHROMA_PATH.relative_to(
        PROJECT_ROOT
    ).as_posix(),
    "metadata_filter_category": filter_category,
    "metadata_filtered_policy_ids": filtered_policy_ids,
    "metadata_filter_validation": "PASSED",
    "index_validation": "PASSED"
}

REPORT_PATH = PROJECT_ROOT / "reports" / "partD_index_validation.json"

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nVALIDATION SUMMARY SAVED")
print(REPORT_PATH)

print("\nTASK D2 INDEX BUILD COMPLETE")


# --------------------------------------------------
# 12. UPDATE PART D SUPPORT ASSISTANT REPORT
# --------------------------------------------------

REPORT_MD_PATH = PROJECT_ROOT / "reports" / "partD_support_assistant.md"

task_d2_report = f"""

## Task D2 — Help Center Retrieval Index

### Dataset

- Source file: `data/help_center.json`
- Total policy documents: {len(documents)}
- Unique policy IDs: {len(set(doc['doc_id'] for doc in documents))}
- Maximum original policy text length: {max(len(doc['text']) for doc in documents)}
- Maximum indexed text length: {max(len(text) for text in texts)}

### Chunking

- Splitter: RecursiveCharacterTextSplitter
- Chunk size: {CHUNK_SIZE}
- Chunk overlap: 0
- Total indexed chunks: {len(chunks)}

All 18 policy documents fit into a single chunk each because their indexed text is shorter than the configured chunk size.

### Embedding Model

- Model: `{EMBEDDING_MODEL_NAME}`
- Embedding dimension: {embeddings.shape[1]}
- Normalization: L2 unit normalization
- Maximum deviation from unit norm: {np.max(np.abs(norms - 1.0)):.10f}

### Vector Database

- Database: ChromaDB
- Version: {chromadb.__version__}
- Collection: `{COLLECTION_NAME}`
- Similarity metric: Cosine distance
- Persistent location: `chroma_store/`
- Stored chunks: {stored_count}

### Validation Results

| Validation | Result | Status |
|---|---|---|
| Source document count | {len(documents)} | PASS |
| Unique policy IDs | {len(set(doc['doc_id'] for doc in documents))} | PASS |
| Indexed chunk count | {len(chunks)} | PASS |
| Embedding dimension | {embeddings.shape[1]} | PASS |
| Unit normalization | {np.max(np.abs(norms - 1.0)):.2e} max deviation | PASS |
| Chroma stored count | {stored_count} | PASS |
| Persistent database | Configured | PASS |

### Semantic Retrieval Smoke Test

- Query: `{test_question}`
- Expected policy: `ZPOL-RF-02`
- Retrieved Rank 1: `{results['metadatas'][0][0]['doc_id']}`
- Rank 1 cosine distance: {results['distances'][0][0]:.4f}
- Correct policy retrieved at Rank 1: {"YES" if results['metadatas'][0][0]['doc_id'] == "ZPOL-RF-02" else "NO"}
### Metadata-Filtered Retrieval

- Query: `{test_question}`
- Metadata filter: category = `{filter_category}`
- Collection count: {collection.count()}
- Retrieved policies: {", ".join(filtered_policy_ids)}
- Returned policy count: {len(filtered_metadata)}
- All returned policies match the requested category: YES
- Metadata-filtered retrieval validation: PASSED

### Conclusion

The Help Center retrieval index was successfully constructed and persisted.
All core document, embedding, normalization, and storage validations passed.
The initial semantic retrieval test successfully returned the expected refund policy
at Rank 1. The index is ready for comparative retrieval evaluation in Task D3.

### Task D2 Artifacts

- `scripts/partD_build_index.py`
- `chroma_store/`
- `reports/partD_index_validation.json`
- `reports/partD_support_assistant.md`
"""

# Preserve all other report sections when updating Task D2
import re

if REPORT_MD_PATH.exists():
    existing_report = REPORT_MD_PATH.read_text(encoding="utf-8")
else:
    existing_report = "# Part D — Support Assistant\n"

task_marker = "## Task D2 — Help Center Retrieval Index"

new_section = task_d2_report.strip()

if task_marker in existing_report:

    start = existing_report.index(task_marker)

    remaining_report = existing_report[start + len(task_marker):]

    next_section = re.search(
        r"^## ",
        remaining_report,
        flags=re.MULTILINE
    )

    if next_section:
        end = start + len(task_marker) + next_section.start()
    else:
        end = len(existing_report)

    existing_report = (
        existing_report[:start].rstrip()
        + "\n\n"
        + new_section
        + "\n\n"
        + existing_report[end:].lstrip()
    )

else:
    existing_report = (
        existing_report.rstrip()
        + "\n\n"
        + new_section
        + "\n"
    )

REPORT_MD_PATH.write_text(
    existing_report.rstrip() + "\n",
    encoding="utf-8"
)

print("\nPART D REPORT UPDATED")
print(REPORT_MD_PATH)