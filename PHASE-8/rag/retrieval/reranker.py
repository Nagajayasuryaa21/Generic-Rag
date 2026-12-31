"""
Cross-encoder reranking: a different, more accurate but much slower way to
score (query, document) relevance than anything you've used so far.

Bi-encoders (what embedding_provider.embed() does, for both your chunks and
your query) encode the query and each document SEPARATELY into vectors, then
compare them with cosine similarity. That's fast specifically because every
chunk's vector can be computed ONCE at ingestion time — the model never looks
at the query and a document together. A cross-encoder does the opposite: it
feeds the query and ONE document into the model TOGETHER in a single forward
pass, so it can attend across both and judge relevance far more precisely.
The cost is that this can't be precomputed — every (query, document) pair
needs its own fresh forward pass, at query time, for every query you ever ask.

That's why reranking is always a SECOND stage layered on top of retrieval,
never a replacement for it: use the cheap bi-encoder/BM25 methods to pull a
candidate pool of maybe 10-20 plausible chunks, then spend the expensive
cross-encoder pass only on that small pool — never your whole corpus.
"""

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """
    TODO:

    __init__(self, model_name: str):
        - self.model = CrossEncoder(model_name)
          (first run downloads the model from the HuggingFace Hub — a
          one-time cost, cached locally on disk after that; no OpenAI key
          needed, this runs entirely locally)

    rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        - candidates: list of {"id", "text", "metadata", "score"} dicts —
          the same shape your BM25/dense results already use. That's
          deliberate: it's what lets this function slot into the hybrid
          branch in rag/pipeline.py without inventing a new data shape.
        - build a list of (query, candidate["text"]) tuples, one per
          candidate, in the SAME order as `candidates`
        - pair_scores = self.model.predict(pairs) — one float per pair, in
          that same order. These are NOT like BM25 scores or cosine
          similarities — they're raw, unbounded logits (can be negative,
          can exceed 1). Higher still always means "more relevant"; that's
          all that matters for sorting.
        - sort candidates by their new score, descending, and return only
          the top `top_k`. Overwrite each returned candidate's "score" field
          with its NEW cross-encoder score — the bi-encoder/BM25 score it
          arrived with is no longer the signal that determined this order,
          so returning it unchanged would be misleading.
    """
    
    def __init__(self, model_name: str):
      self.model = CrossEncoder(model_name)
    
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
      if not candidates:
        return []
      _lst = [(query,chunk["text"]) for chunk in candidates]
      pair_scores = self.model.predict(_lst)
      ranked = sorted(zip(candidates, pair_scores), key=lambda x: x[1], reverse=True)
      response = []
      for p in ranked:
        cand = p[0]
        score = p[1]
        response.append({**cand, "score": float(score)})
      return response[:top_k]
      
      
        
if __name__ == "__main__":
    r = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    cands = [
        {"id": "1", "text": "Bananas are yellow fruit.", "metadata": {}, "score": 9.0},
        {"id": "2", "text": "To reset your password, click Forgot Password.", "metadata": {}, "score": 1.0},
    ]
    print(r.rerank("how do I reset my password", cands, 2))