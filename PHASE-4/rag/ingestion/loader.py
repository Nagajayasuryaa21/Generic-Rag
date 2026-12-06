"""
Document loading — same job as load_documents() in Phase 1, just living in its
own module now instead of being mixed into one big script.
"""

import glob
import os


def load_documents(data_dir: str) -> list[tuple[str, str]]:
    """
    Read every .txt file in data_dir.

    Returns a list of (filename, full_text) tuples.

    You already wrote a working version of this in Phase 1. Port it over here,
    and this time:
    - sort the file list so runs are deterministic (the Phase 1 TODO asked for
      this but it's easy to skip — worth doing now)
    - think about whether a broad try/except around the whole function is
      actually earning its keep, given what it cost you in Phase 1 debugging
    - no stray debug print() left behind this time
    """
    # raise NotImplementedError
    files = os.listdir(data_dir)
    files.sort()
    lst = []
    for file in files:
      if file.endswith(".txt"):
        with open(f"{data_dir}/{file}","r") as f:
          value=f.read()
        lst.append((file,value))
    return lst
        
