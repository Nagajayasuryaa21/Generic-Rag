import glob
import os


def load_documents(data_dir: str) -> list[tuple[str, str]]:
    paths = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    documents = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            documents.append((os.path.basename(path), f.read()))
    return documents
