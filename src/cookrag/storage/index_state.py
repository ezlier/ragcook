from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

STATE_FILENAME = "index_state.json"


@dataclass
class IndexState:
    signature: dict
    documents: dict[str, dict]
    build_id: str = ""
    updated_at: str = ""

    @classmethod
    def load(cls, path: Path) -> IndexState | None:
        if not path.exists():
            return None

        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            signature=payload.get("signature", {}),
            documents=payload.get("documents", {}),
            build_id=payload.get("build_id", ""),
            updated_at=payload.get("updated_at", ""),
        )

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "signature": self.signature,
            "documents": self.documents,
            "build_id": self.build_id,
            "updated_at": self.updated_at,
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    def signature_matches(self, signature: dict) -> bool:
        return self.signature == signature

    def docs_to_rebuild(self, current_hashes: dict[str, str]) -> list[str]:
        return [
            doc_id
            for doc_id, content_hash in sorted(current_hashes.items())
            if (self.documents.get(doc_id) or {}).get("content_hash") != content_hash
        ]

    def docs_removed(self, current_hashes: dict[str, str]) -> list[str]:
        return sorted(
            doc_id
            for doc_id in self.documents
            if doc_id not in current_hashes
        )

