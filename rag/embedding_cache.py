import json
import os
from typing import Callable, Dict, List, Tuple


def load_cache(path: str) -> Dict[str, List[float]]:
    if not os.path.exists(path):
        return {}
    cache: Dict[str, List[float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cache[row["id"]] = row["values"]
    return cache


def append_cache(path: str, entries: Dict[str, List[float]]) -> None:
    if not entries:
        return
    with open(path, "a", encoding="utf-8") as f:
        for cid, values in entries.items():
            f.write(json.dumps({"id": cid, "values": values}) + "\n")


def embed_with_cache(
    client,
    chunks,
    cache: Dict[str, List[float]],
    embed_fn: Callable[[object, List[str]], List[List[float]]],
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    all_vectors: Dict[str, List[float]] = {}
    misses = []
    for c in chunks:
        if c.id in cache:
            all_vectors[c.id] = cache[c.id]
        else:
            misses.append(c)

    newly: Dict[str, List[float]] = {}
    if misses:
        vectors = embed_fn(client, [c.text for c in misses])
        for c, vec in zip(misses, vectors):
            all_vectors[c.id] = vec
            newly[c.id] = vec
    return all_vectors, newly
