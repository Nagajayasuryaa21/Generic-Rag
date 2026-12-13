"""
Phase 1-3 only had one chunking strategy: fixed-size slicing, which cuts
every N characters regardless of what's at that boundary — it doesn't care if
it slices through the middle of a sentence or a word. This phase adds two
strategies that try to respect the text's own structure, and a dispatcher
that picks one by name — mirroring how the reference repo's
chunk_processor.py routes between recursive/fixed/semantic/token/llm based on
a `chunking_strategy` field on the ingest request.
"""
import re
import numpy as np
from numpy import dot
from numpy.linalg import norm
from langchain_text_splitters import RecursiveCharacterTextSplitter


def fixed_size_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Your Phase 1-3 chunk_text(), renamed now that it's one of several
    strategies instead of the only one. Logic unchanged — it's already
    correct, nothing to redo here.
    """
    prefix = ""
    value = ""
    lst = []
    for i in text:
        value += i
        if len(value) == chunk_size:
            prefix = value[overlap * -1:]
            lst.append(value)
            value = prefix
    lst.append(value)
    return lst


def recursive_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Instead of slicing at a fixed character count, this tries natural
    boundaries first — paragraph breaks, then sentence/line breaks, then word
    breaks — only falling back to a raw character cut if a piece still
    doesn't fit within chunk_size. That ordered fallback through
    coarser-to-finer separators is what "recursive" refers to.

    Unlike fixed_size_chunk, don't hand-roll this one. LangChain's
    RecursiveCharacterTextSplitter already implements exactly this strategy
    well-tested, and reaching for an existing library here (rather than
    reinventing it) is the right call — the learning goal of this function is
    understanding WHAT recursive chunking does and why it helps, not
    re-deriving the implementation.

    TODO:
    - from langchain_text_splitters import RecursiveCharacterTextSplitter
    - splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
      (its default separator list — ["\\n\\n", "\\n", " ", ""] — already is
      the coarse-to-fine strategy described above; you don't need to pass
      separators yourself unless you want to experiment)
    - return splitter.split_text(text)
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=overlap)
    return text_splitter.split_text(text)
    
    # raise NotImplementedError

def cosine_similarity(a,b):
    return dot(a, b) / (norm(a) * norm(b))
    

def semantic_chunk(text: str, embedding_provider, breakpoint_percentile: int = 95, max_chunk_size: int = 1500) -> list[str]:
    """
    The idea: split into sentences, embed each one, and only start a new
    chunk where two consecutive sentences are semantically far apart — i.e.
    where the actual topic shifts. Unlike the other two strategies, chunk
    boundaries here are decided by MEANING, not by character count or
    punctuation alone.

    TODO, in order:
    1. Split `text` into sentences. A simple approach:
       re.split(r'(?<=[.!?])\\s+', text)
       (splits after '.', '!', or '?' followed by whitespace — imperfect,
       e.g. it'll mis-split on abbreviations like "e.g." or "Mr.", but that's
       a known, acceptable limitation here, not something to solve with a
       heavier NLP library)
    2. Embed every sentence in ONE batched call:
       embedding_provider.embed(sentences)
       (reusing the same EmbeddingProvider interface from Phase 2 — this
       function needs one passed in, same as the dispatcher below)
    3. For each pair of CONSECUTIVE sentences, compute the cosine distance
       between their embeddings:
           cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))
           distance = 1 - cosine_similarity(a, b)
       (numpy is already installed — np.dot/np.linalg.norm or
       np.linalg.norm work fine; pure-Python sums work too)
    4. You now have one distance per adjacent sentence pair — these are your
       candidate breakpoints. Pick a threshold: the Nth percentile of all
       distances in THIS document (breakpoint_percentile, default 95 — only
       the most dramatic topic shifts become breakpoints). numpy.percentile()
       computes this directly.
    5. Walk through the sentences in order. Start a new chunk every time you
       cross a breakpoint (distance to the next sentence exceeds the
       threshold); otherwise keep appending to the current chunk. Join each
       chunk's sentences back into one string with spaces.
    6. Guard against a runaway chunk: if a resulting chunk's length exceeds
       max_chunk_size, split just that one chunk further using
       fixed_size_chunk() as a fallback. Semantic chunking can occasionally
       produce an oversized chunk when a long stretch of text has no strong
       topic shift in it at all.

    Returns list[str], same shape as the other two strategies.
    """
    
    # lst = re.split(r'(?<=[.!?])\s+', text)
    lst = [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    if len(lst) in[0,1]:
        return lst
    lst_embedd = embedding_provider.embed(lst)
    distances = []
    for i in range(len(lst)-1):
        # if embeded_pointer:
        distances.append(1 - cosine_similarity(lst_embedd[i],lst_embedd[i+1]))
    
    threshold = np.percentile(distances,breakpoint_percentile)
    
    chunks = []
    value = lst[0] + " "
    
    for i in range(0,len(distances)):
        if distances[i] > threshold:
            chunks.append(value)
            value = lst[i+1] + " "
        else:
            value += lst[i+1] + " "
    chunks.append(value)
    
    final_lst = []
    for i in range(0,len(chunks)):
        if len(chunks[i]) > max_chunk_size:
            n_lst = fixed_size_chunk(chunks[i],chunk_size=max_chunk_size,overlap=50)
            final_lst.extend(n_lst)
        else:
            final_lst.append(chunks[i])
    
    
    return final_lst
            
            
        
    # raise NotImplementedError


def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
    strategy: str = "fixed",
    embedding_provider=None,
) -> list[str]:
    """
    Single entry point the rest of the codebase calls — same role Phase 1-3's
    chunk_text() played, now routing to whichever strategy is requested.
    Existing callers that don't pass `strategy` (e.g.
    IngestionPipeline.ingest()) keep working unchanged, since it defaults to
    "fixed" — identical behavior to every prior phase.

    TODO:
    - if strategy == "fixed": return fixed_size_chunk(text, chunk_size, overlap)
    - elif strategy == "recursive": return recursive_chunk(text, chunk_size, overlap)
    - elif strategy == "semantic":
        raise a clear error if embedding_provider is None (semantic chunking
        can't run without one), otherwise return
        semantic_chunk(text, embedding_provider)
    - else: raise a clear error naming the unknown strategy
    """
    # if strategy == "fixed":
    #     return fixed_size_chunk(text, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_chunk(text, chunk_size, overlap)
    elif strategy == "semantic":
        return semantic_chunk(text=text,embedding_provider=embedding_provider, max_chunk_size=chunk_size)
    else:
        return fixed_size_chunk(text, chunk_size, overlap)
    
    # raise NotImplementedError
