"""
Chunking — same job as chunk_text() in Phase 1.
"""


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split `text` into overlapping fixed-size chunks (by character count).

    You already got this fully correct in Phase 1 (sliding window, no dropped
    characters, trailing partial chunk included). Port that implementation
    over as-is — nothing new to design here, this module is just about moving
    working code into its proper place.
    """
    # raise NotImplementedError
    
    prefix = ""
    value = ""
    lst = []
    for i in text:
        value+=i
        if len(value)==chunk_size:
            prefix = value[overlap*-1:]
            lst.append(value)
            value = prefix
    lst.append(value)
    
    return lst
