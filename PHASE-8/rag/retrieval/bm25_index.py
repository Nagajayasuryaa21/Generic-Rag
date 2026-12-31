"""
BM25 is "sparse" retrieval: unlike vector search, it doesn't care about
meaning at all — it scores a document by how often the query's exact tokens
appear in it, weighted so rare tokens matter more than common ones. That's
exactly what vector search is weak at: an exact product code, an error
message, a proper noun — things that should match verbatim but might embed
"close enough" to unrelated text. Combining both (this phase's point) catches
what either one misses alone.

Unlike the chunking/embedding libraries you've reached for in earlier phases,
BM25's actual scoring formula (IDF-weighted term frequency, length-normalized)
has enough moving parts that re-deriving it isn't the valuable part here —
`rank_bm25`'s BM25Okapi class implements the real Okapi BM25 formula. The
value in this exercise is building the INDEX correctly and understanding what
it needs as input, not reimplementing term-frequency math.
"""

from rank_bm25 import BM25Okapi


class BM25Index:
  
  def __init__(self, ids: list[str], documents: list[str], metadatas: list[dict]):
    tokenized_corpus = [a.lower().split() for a in documents]
    self.bm25 = BM25Okapi(tokenized_corpus)
    self.ids = ids
    self.documents = documents
    self.metadatas = metadatas
    
  def search(self, query: str, top_k: int) -> list[dict]:
    tokenized_query = query.lower().split()
    scores = self.bm25.get_scores(tokenized_query)
    scores_ordered = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    final = [
      {
          "id":self.ids[i],
          "text": self.documents[i],
          "metadata": self.metadatas[i],
          "score": float(scores[i])
        }
      for i in scores_ordered[:top_k]
    ]
    
    # for i in range(0,len(self.documents)):
    #   if scores_ordered[i] < top_k:
    #     obj = {
    #       "id":self.ids[i],
    #       "text": self.documents[i],
    #       "metadata": self.metadatas[i],
    #       "score": scores[i]
    #     }
    #     final.append(obj)
    
    return final
    
    
    """
    TODO:

    __init__(self, ids: list[str], documents: list[str], metadatas: list[dict]):
        - tokenize each document — a simple approach is good enough here:
          doc.lower().split() (whitespace tokens, no stemming/stopword
          removal; punctuation sticks to adjacent words, e.g. "problem."
          won't match a query token "problem" — a known, acceptable
          imprecision, not something to fix in this phase)
        - build self.bm25 = BM25Okapi(tokenized_corpus)
        - keep ids, documents, and metadatas around (same order as the
          corpus you tokenized) so a result can be mapped back to its
          original id/text/metadata

    search(self, query: str, top_k: int) -> list[dict]:
        - tokenize the query the same way as the documents
        - scores = self.bm25.get_scores(tokenized_query) — one float score
          per document in the corpus, same order you built the index in
        - take the indices of the top_k highest scores (don't forget: you
          want the HIGHEST scores, and you need the original index to look
          up id/document/metadata — zip/enumerate + sorted(..., reverse=True)
          is one way; np.argsort is another)
        - return a list of dicts, one per result, in descending score order:
          {"id": ..., "text": ..., "metadata": ..., "score": ...}
          (this mirrors the shape dense vector search already gives you, so
          rag/pipeline.py can treat both result sets uniformly)
    """
      

def main():
  idx = BM25Index(["a","b","c"],
                ["reset password", "billing error 402", "password policy"],
                [{}, {}, {}])
  print(idx.search("password", 2))
    
if __name__ == "__main__":
  print("Started Mian")
  main()
  