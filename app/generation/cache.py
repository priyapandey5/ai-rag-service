import hashlib
import json
from collections import OrderedDict

class QueryCache:
    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self._store: OrderedDict[str, dict] = OrderedDict()

    @staticmethod
    def make_key(query: str, mode: str, top_k: int) -> str:
        payload = json.dumps(
            {"q": query.strip().lower(), "mode": mode, "top_k": top_k},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key: str, value: dict):
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self):
        self._store.clear()