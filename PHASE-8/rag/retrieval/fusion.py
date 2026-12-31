"""
Reciprocal Rank Fusion (RRF) — how two independently-ranked result lists (one
from dense vector search, one from BM25) get merged into a single ranking.

The key idea it solves: a vector distance and a BM25 score are on completely
different, incomparable scales — you can't just add them together or decide
one "0.82" beats one "7.4". RRF sidesteps this entirely by throwing away the
raw scores and using only RANK POSITION (1st, 2nd, 3rd place...) from each
list. A document that ranks well in BOTH lists accumulates a high combined
score; a document that only one method found at all still gets some credit,
just less.
"""


def reciprocal_rank_fusion(ranked_id_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """
    ranked_id_lists: multiple lists of chunk ids, each already sorted
    best-first by whatever method produced it (e.g. one list from dense
    vector search, one from BM25). A given id may appear in some lists and
    not others, or not at all in a given list.

    TODO:
    - for every id appearing in ANY of the lists, compute its fused score as
      the SUM, over every list it appears in, of 1 / (k + rank) — where rank
      is that id's 1-indexed position in that particular list (1st place →
      rank=1, not 0). An id absent from a list simply contributes nothing
      from that list, not a zero term with the division still applied.
    - k is a damping constant (60 is the commonly-cited default from the
      original RRF paper) — it softens the difference between e.g. rank 1
      and rank 2 so one list's #1 doesn't automatically dominate.
    - return a list of (id, fused_score) tuples sorted by fused_score
      descending.

    This function doesn't know or care what the ids point to — it's pure
    ranking arithmetic. rag/pipeline.py is responsible for turning the
    winning ids back into actual chunk text/metadata afterward.
    """
    scores = {}
    for rank_list in ranked_id_lists:
      for rank, chunk_id in enumerate(rank_list, start=1):
        scores[chunk_id] = scores.get(chunk_id,0)+(1/(k+rank))
    # return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return sorted(scores.items(), key= lambda item: item[1], reverse=True)
        
    # raise NotImplementedError


if __name__ == "__main__":
    print(reciprocal_rank_fusion([["C", "A", "D"], ["A", "B", "C"]]))