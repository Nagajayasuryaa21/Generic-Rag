"""
This is the payoff for the VectorStore interface you designed back in Phase 2:
once this class correctly implements add/query/count/reset/get_all, swapping
`get_vector_store()` in dependencies.py from ChromaVectorStore to
MilvusVectorStore is the ONLY other change needed in the entire app.
rag/pipeline.py, rag/retrieval/bm25_index.py, main.py — none of them know or
care which vector database is actually storing the vectors. That's the whole
point of building against an interface instead of a concrete class.

Milvus is a different kind of library than ChromaDB, so this file leans on
more up-front API reference than earlier vectorstore work did — the concepts
(storage, search, count, reset, get-everything) are all ones you've already
built once; what's new here is Milvus's specific vocabulary for them.

Prerequisite: `docker compose up -d` in this folder (see docker-compose.yml)
to actually have a Milvus server running at localhost:19530 to connect to.
"""

from pymilvus import CollectionSchema, DataType, FieldSchema, connections, utility, Collection

from rag.config import (
    EMBEDDING_DIM,
    MILVUS_COLLECTION_NAME,
    MILVUS_HOST,
    MILVUS_INDEX_TYPE,
    MILVUS_METRIC_TYPE,
    MILVUS_PORT,
)
from rag.vectorstore.base import VectorStore


class MilvusVectorStore(VectorStore):
  
  def __init__(self):
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    self._setup_collection()
  
  def _setup_collection(self):
    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=256, is_primary=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]
    if not utility.has_collection(MILVUS_COLLECTION_NAME):
      Collection(name=MILVUS_COLLECTION_NAME, schema=CollectionSchema(fields=fields))
    self.collection = Collection(MILVUS_COLLECTION_NAME)
    self.collection.create_index(
        field_name="embedding",
        index_params={"index_type": MILVUS_INDEX_TYPE,
                      "metric_type": MILVUS_METRIC_TYPE,
                      "params": {"M": 8, "efConstruction": 64}},
    )
    self.collection.load()
    
  def add(self, ids, embeddings, documents, metadatas):
    self.collection.insert([
        ids,
        documents,
        [m["source"] for m in metadatas],
        [m["chunk_index"] for m in metadatas],
        embeddings,
    ])
    self.collection.flush()
  
  def count(self) -> int:
    return self.collection.num_entities
  
  def reset(self):
    utility.drop_collection(MILVUS_COLLECTION_NAME)
    self._setup_collection()
  
  
  def query(self, query_embedding, top_k):
    search_params = {"metric_type": MILVUS_METRIC_TYPE, "params": {"ef": 64}}
    results = self.collection.search(
              data=[query_embedding], anns_field="embedding", param=search_params,
              limit=top_k, output_fields=["text", "source", "chunk_index"],
          )
    hits = results[0]
    return {
      "ids":       [[hit.id for hit in hits]],
      "documents": [[hit.entity.get("text") for hit in hits]],
      "metadatas": [[{"source": hit.entity.get("source"),
                      "chunk_index": hit.entity.get("chunk_index")} for hit in hits]],
      "distances": [[hit.distance for hit in hits]],
    }
      
  def get_all(self):
    rows = self.collection.query(
        expr='id != ""', output_fields=["id", "text", "source", "chunk_index"],
        limit=10000,
    )
    return {"ids": [r["id"] for r in rows], "documents": [r["text"] for r in rows], "metadatas": [{"source":r["source"],"chunk_index":r["chunk_index"]} for r in rows]}
    
    
    
    
    
    """
    TODO:

    __init__(self):
        - connections.connect(host=MILVUS_HOST, port=MILVUS_PORT) — opens the
          connection pymilvus uses for every call below (no client object to
          hold onto, unlike Chroma's PersistentClient)
        - Define the schema as a list of FieldSchema objects — this is the
          Milvus equivalent of Chroma's implicit "ids/documents/metadatas"
          shape, but explicit and typed. You need (at least):
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=256, is_primary=True)
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535)
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512)
            FieldSchema(name="chunk_index", dtype=DataType.INT64)
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
          (This flattens each chunk's metadata dict {"source", "chunk_index"}
          into two explicit scalar columns — Milvus collections are typed and
          columnar, not schemaless the way Chroma's metadata dict is. You'll
          reassemble the dict shape again in query()/get_all() below, so
          nothing outside this file ever has to know this flattening happened.)
        - if not utility.has_collection(MILVUS_COLLECTION_NAME): create one
          with Collection(name=MILVUS_COLLECTION_NAME, schema=CollectionSchema(fields=[...]))
        - either way, get a handle: self.collection = Collection(MILVUS_COLLECTION_NAME)
        - create_index (only matters the first time, but harmless to call
          again): self.collection.create_index(
              field_name="embedding",
              index_params={"index_type": MILVUS_INDEX_TYPE, "metric_type": MILVUS_METRIC_TYPE,
                             "params": {"M": 8, "efConstruction": 64}},
          )
        - self.collection.load() — required before you can search; a
          collection that exists but isn't loaded can't be queried
        - Tip: the create-schema-if-missing + create_index + load sequence is
          exactly what reset() also needs after dropping the collection —
          worth factoring into a small private helper both methods call.

    add(self, ids, embeddings, documents, metadatas):
        - Milvus's insert takes one list PER FIELD, in the same order you
          defined the schema fields, each list the same length (one entry
          per chunk) — not one dict per chunk like Chroma's add():
              self.collection.insert([
                  ids,
                  documents,
                  [m["source"] for m in metadatas],
                  [m["chunk_index"] for m in metadatas],
                  embeddings,
              ])
        - self.collection.flush() afterward — Milvus buffers inserts, and
          without a flush, count() and search() may not immediately reflect
          what you just inserted.

    query(self, query_embedding, top_k):
        - search_params = {"metric_type": MILVUS_METRIC_TYPE, "params": {"ef": 64}}
        - results = self.collection.search(
              data=[query_embedding], anns_field="embedding", param=search_params,
              limit=top_k, output_fields=["text", "source", "chunk_index"],
          )
        - results[0] is a list of "hits", one per match, each with .id,
          .distance, and .entity.get("text")/.entity.get("source")/
          .entity.get("chunk_index"). Reshape these into EXACTLY the same
          nested shape ChromaVectorStore.query() returns — one query, so
          everything wrapped in an outer list of length 1:
              {"ids": [[...]], "documents": [[...]],
               "metadatas": [[{"source": ..., "chunk_index": ...}, ...]],
               "distances": [[...]]}
          (Rebuilding that metadata dict per hit from the two flattened
          fields is the mirror image of what add() flattened on the way in.)
        - Gotcha worth knowing, not fixing: for metric_type="COSINE", Milvus's
          `.distance` is actually a SIMILARITY score (higher = more similar),
          the opposite convention from Chroma's cosine DISTANCE (lower = more
          similar). Ranking order is still correct either way — Milvus always
          returns best matches first — only the number's meaning flipped.
          Nothing downstream compares this number against a threshold, so
          this doesn't need reconciling, just don't be confused if a "good
          match" now shows a high number instead of a low one.

    count(self) -> int:
        - self.collection.num_entities

    reset(self) -> None:
        - utility.drop_collection(MILVUS_COLLECTION_NAME), then redo the
          create-schema + create_index + load sequence from __init__ (this
          is the helper mentioned above paying for itself)

    get_all(self) -> dict:
        - Unlike Chroma's parameterless .get(), Milvus's query() requires a
          boolean filter expression — there's no literal "give me everything"
          call. The common trick for a VARCHAR primary key: query with
          expr='id != ""' (true for every real row) and an explicit limit
          covering your whole corpus (e.g. limit=10000 — fine at this
          project's scale):
              rows = self.collection.query(
                  expr='id != ""', output_fields=["id", "text", "source", "chunk_index"],
                  limit=10000,
              )
          - rows is a flat list of dicts. Reshape into Chroma's get_all()
            shape — FLAT this time, no extra nesting (this is what
            BM25Index.__init__ consumes directly):
              {"ids": [...], "documents": [...], "metadatas": [...]}
    """
