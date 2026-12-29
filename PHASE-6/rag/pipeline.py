"""
This is the new piece Phase 1 didn't have: an orchestration layer that wires
the independent pieces (loader, chunker, embedding provider, vector store,
generator) together, without any of those pieces knowing about each other.

In Phase 1's main(), all of this wiring was inline in one function, directly
calling concrete functions. The point of this phase is dependency injection:
these pipeline classes take an EmbeddingProvider and a VectorStore as
constructor arguments (interfaces, not concrete classes) — so cli.py decides
*which* concrete implementations to use, and the pipeline code itself never
hardcodes "OpenAI" or "Chroma" anywhere. That's what makes Phase 7 (swapping
in Milvus) possible without editing this file at all.
"""

from rag.embeddings.base import EmbeddingProvider
from rag.vectorstore.base import VectorStore
from rag.ingestion.loader import load_documents
from rag.ingestion.chunking import chunk_text
from rag.config import CHUNK_SIZE, CHUNK_OVERLAP, RERANK_POOL_MULTIPLIER
from rag.generation.llm import generate_answer
from rag.retrieval.fusion import reciprocal_rank_fusion
class IngestionPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore):
        """TODO: store both arguments on self."""
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
      #   raise NotImplementedError
   

    def ingest(self, data_dir: str) -> None:
       """
        TODO, in order:
        1. load_documents(data_dir) from rag.ingestion.loader
        2. for each (filename, text), chunk_text(...) from
           rag.ingestion.chunking, and build the same per-chunk dicts you used
           in Phase 1 ({"id", "text", "source", "chunk_index"})
        3. decide whether to skip embedding: this is where the Phase 1
           count()-vs-len(chunks) check belongs now — call
           self.vector_store.count() yourself, compare it, and only call
           self.embedding_provider.embed(...) if you actually need to insert
        4. if inserting: embed the chunk texts, then self.vector_store.add(...)
           with the ids/embeddings/documents/metadatas built from the chunks
        """
       documents = load_documents(data_dir)
       allchunks = []
       for filename,text in documents:
          for i,text in enumerate(chunk_text(text = text, chunk_size = CHUNK_SIZE, overlap = CHUNK_OVERLAP)):
             allchunks.append(
                {
                   "id":f"{filename}-{i}",
                   "text":text,
                   "chunk_index":i,
                   "source":filename
                }
             )
       try:
            if self.vector_store.count() == len(allchunks):
               print(f"Chunk Already Present skipping the embedding")   
            else:
               if self.vector_store.count() > 0:
                  self.vector_store.reset()
               embeddings = self.embedding_provider.embed([chunk["text"] for chunk in allchunks])
               
               self.vector_store.add(
                  ids=[chunk["id"] for chunk in allchunks],
                  embeddings=embeddings,
                  documents=[chunk["text"] for chunk in allchunks],
                  metadatas=[{"source":chunk["source"],"chunk_index":chunk["chunk_index"]} for chunk in allchunks]
               )
               print("Data ingested in vector db")
       except Exception as e:
            print("Something went wrong in ingest flow")         


class RetrievalPipeline:
    def __init__(self, embedding_provider: EmbeddingProvider, vector_store: VectorStore, bm25_index=None, reranker=None):
        """
        TODO: store embedding_provider, vector_store, and bm25_index as
        before (already done below), plus reranker on self too — it's None
        unless rerank=True is actually requested in ask().
        """
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
      #   raise NotImplementedError


    def ask(self, question: str, top_k: int, mode: str = "vector", rerank: bool = False) -> dict:
        """
        Your existing vector-mode logic below is correct and unchanged —
        that's mode == "vector". This phase adds two more:

        mode == "keyword":
        - self.bm25_index.search(question, top_k) -> list[dict], each with
          "id"/"text"/"metadata"/"score" (see rag/retrieval/bm25_index.py)
        - generate_answer(question, [r["text"] for r in those results])
        - shape the return dict the SAME way the vector branch already does
          (see note below — this matters for main.py)

        mode == "hybrid":
        1. Run BOTH searches, asking each for more than top_k candidates
           (e.g. top_k * 2) since fusion needs room to re-rank:
           - dense: self.vector_store.query(...) — note its raw result
             already includes an "ids" key alongside documents/metadatas
           - sparse: self.bm25_index.search(question, top_k * 2)
        2. Pull out just the ranked id lists from each
           (dense_result["ids"][0], and [r["id"] for r in sparse_results])
           and pass both to reciprocal_rank_fusion() from
           rag.retrieval.fusion — that gives you (id, fused_score) pairs
           sorted best-first. Take the first top_k ids.
        3. Build a lookup of id -> (text, metadata) by merging BOTH result
           sets (dense's documents/metadatas and sparse's text/metadata) —
           an id could have come from either or both searches, but either
           source has the same text/metadata for a given id, so merging is
           safe. Use it to turn your fused top_k ids back into actual chunk
           text/metadata in fused-rank order.
        4. generate_answer(question, <those top_k texts, in fused order>)

        IMPORTANT for main.py to keep working unchanged: whatever you return
        from ask() needs to keep the SAME shape across all three modes —
        nested-list "documents"/"metadatas"/"distances" (one list per key,
        wrapping the actual per-chunk values), plus "llm_response". For
        keyword/hybrid, put the BM25/RRF score where "distances" goes — it's
        not literally a vector distance there, but reusing the same key/shape
        means main.py's existing result["distances"][0] access doesn't need
        to change per mode.

        --- Phase 6 addition: rerank=True (only meaningful in "hybrid") ---
        Your hybrid branch below already fuses to exactly `rrf[:top_k]`. To
        rerank, it needs to fetch a BIGGER pool first, since reranking only
        helps if there's more than top_k candidates to pick the best of:

        1. Decide a pool size: `top_k * RERANK_POOL_MULTIPLIER` (from
           rag.config) if rerank else just top_k — then use THAT value
           everywhere you currently slice `rrf[:top_k]` and request
           candidates from bm25_index.search(...)/vector_store.query(...).
        2. If rerank: build `candidates = [{"id": chunk_id, "text": _dict[chunk_id][0],
           "metadata": _dict[chunk_id][1], "score": score} for chunk_id, score
           in rrf[:pool_size]]`, then call
           `reranked = self.reranker.rerank(question, candidates, top_k)`.
           `reranked` is already sorted, already truncated to top_k, and
           already has the shape you need — pull hybrid_response/metadatas/
           distances straight out of it (reranked[i]["text"], ["metadata"],
           ["score"]) instead of out of `_dict`/`rrf` directly.
        3. If not rerank: everything works exactly as it does today — this
           is purely additive, don't change the non-rerank path's behavior.
        """
        if mode == "keyword":
           lst = self.bm25_index.search(question, top_k)
           llm_response = generate_answer(question = question,retrieved_chunks = [a["text"] for a in lst])
           return {
              "documents": [[a["text"] for a in lst]],
              "metadatas": [[a["metadata"] for a in lst]],
              "distances": [[a["score"] for a in lst]],
              "llm_response":llm_response
           }
         
        elif mode == "hybrid":
           # TODO (Phase 6): see the "rerank=True" section of this method's
           # docstring above — pool size, candidates list, and
           # self.reranker.rerank(...) all slot in around the logic below.
           _dict = {}
           #keyword search Result
           lst = self.bm25_index.search(question, top_k * 2 )
           kword = [a["id"] for a in lst]
           for i in range(len(lst)):
              _dict[lst[i]["id"]] = (lst[i]["text"],lst[i]["metadata"])
           query_embeddings = self.embedding_provider.embed([question])
           query_response = self.vector_store.query(query_embeddings,top_k * 2)
           query = query_response.get("ids",[[]])[0]
           
           for i in range(len(query)):
              _dict[query[i]] = (query_response["documents"][0][i],query_response["metadatas"][0][i])
           
           rrf = reciprocal_rank_fusion([kword,query])
           
           hybrid_response = [_dict[item[0]][0] for item in rrf[:top_k]]
           
           
           if rerank and self.reranker:
              pool_size = top_k*RERANK_POOL_MULTIPLIER
              candidates = [{"id": chunk_id, "text": _dict[chunk_id][0],
               "metadata": _dict[chunk_id][1], "score": score} for chunk_id, score
               in rrf[:pool_size]]
              reranked = self.reranker.rerank(question, candidates, top_k)
              llm_response = generate_answer(question=question,retrieved_chunks=[r["text"] for r in reranked])
              return{
                 "ids":[r["id"] for r in reranked ],
                 "documents":[[r["text"] for r in reranked]],
                 "metadatas": [[r["metadata"] for r in reranked]],
                 "distances": [[r["score"] for r in reranked]],
                 "llm_response":llm_response 
              }
           
           llm_response = generate_answer(question=question,retrieved_chunks=hybrid_response)
           return{
              "ids":_dict.keys(),
              "documents": [hybrid_response],
              "metadatas": [[_dict[item[0]][1] for item in rrf[:top_k]]],
              "distances": [[score for chunk_id, score in rrf[:top_k]]],
              "llm_response":llm_response 
            }
        
           
        query_embeddings = self.embedding_provider.embed([question])
        query_response = self.vector_store.query(query_embeddings,top_k)
        llm_response = generate_answer(question=question,retrieved_chunks=query_response["documents"][0] or [])
        return {
           **query_response,
           "llm_response":llm_response
        }
        
        
