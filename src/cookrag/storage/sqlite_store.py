"""SQLite 事实层。

Chroma 是可重建的索引，SQLite 才是事实源。三张表分工：

- `documents`：文件身份、原文、内容哈希、导入状态与解析告警；
- `recipes`：结构化菜谱字段（难度、份量、原料、步骤）；
- `chunks`：切分结果，`text` 与 `embed_text` 分开存，索引层只读取这里。

幂等的关键在 `replace_document`：同一文档先删旧 chunk 再写新 chunk，
配合 `documents.content_hash` 短路，重复导入不会产生孤儿记录。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from cookrag.schemas.recipe import Chunk, DocStatus, DocType, ParsedDocument

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "cookrag.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    doc_type      TEXT NOT NULL,
    source_path   TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    raw_markdown  TEXT NOT NULL DEFAULT '',
    imported_at   TEXT NOT NULL,
    parse_warnings TEXT NOT NULL DEFAULT '[]',
    status        TEXT NOT NULL DEFAULT 'ok'
);

CREATE TABLE IF NOT EXISTS recipes (
    recipe_id       TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL,
    category_label  TEXT NOT NULL,
    difficulty      INTEGER,
    servings_raw    TEXT,
    description     TEXT,
    ingredients_json TEXT NOT NULL DEFAULT '[]',
    steps_json      TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    seq          INTEGER NOT NULL,
    section      TEXT NOT NULL,
    subsection   TEXT,
    heading      TEXT NOT NULL,
    text         TEXT NOT NULL,
    embed_text   TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    char_count   INTEGER NOT NULL,
    optional     INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section);
CREATE INDEX IF NOT EXISTS idx_recipes_category ON recipes(category);
CREATE INDEX IF NOT EXISTS idx_recipes_name ON recipes(name);
CREATE INDEX IF NOT EXISTS idx_documents_type ON documents(doc_type);
"""


class SQLiteChunkStore:
    """事实层读写。类名沿用既有脚本，职责已扩展为 documents/recipes/chunks。"""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        return self._conn

    def init_db(self) -> None:
        with self._conn:
            self._conn.executescript(SCHEMA)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
        except Exception:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    # ------------------------------------------------------------------ 读

    def get_document(self, source_path: str) -> dict | None:
        row = self._conn.execute(
            "SELECT doc_id, content_hash, status FROM documents WHERE source_path = ?",
            (source_path,),
        ).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0])

    def stats(self) -> dict:
        def scalar(sql: str, params: tuple = ()) -> int:
            row = self._conn.execute(sql, params).fetchone()
            return int(row[0] or 0)

        warnings = 0
        for row in self._conn.execute(
            "SELECT parse_warnings FROM documents WHERE parse_warnings != '[]'"
        ):
            try:
                warnings += len(json.loads(row[0]))
            except (TypeError, ValueError):
                warnings += 1

        sections = {
            row[0]: row[1]
            for row in self._conn.execute(
                "SELECT section, COUNT(*) FROM chunks GROUP BY section ORDER BY 2 DESC"
            )
        }

        return {
            "documents": scalar("SELECT COUNT(*) FROM documents"),
            "recipes": scalar("SELECT COUNT(*) FROM documents WHERE doc_type = 'recipe'"),
            "tips": scalar("SELECT COUNT(*) FROM documents WHERE doc_type = 'tip'"),
            "failed": scalar("SELECT COUNT(*) FROM documents WHERE status = 'failed'"),
            "warned": scalar("SELECT COUNT(*) FROM documents WHERE status = 'warning'"),
            "warnings": warnings,
            "chunks": scalar("SELECT COUNT(*) FROM chunks"),
            "chars": scalar("SELECT COALESCE(SUM(char_count), 0) FROM chunks"),
            "sections": sections,
        }

    def iter_batches(
            self,
            batch_size: int = 32,
            doc_id: str | None = None,
    ) -> Iterator[list[dict]]:
        """按 doc_id、seq 顺序分批读取，并拼出 Chroma 需要的 metadata。"""

        sql = """
            SELECT c.chunk_id, c.text, c.embed_text, c.doc_id, c.seq,
                   c.section, c.subsection, c.heading, c.content_hash, c.optional,
                   d.source_path, d.doc_type,
                   r.name AS recipe_name, r.category, r.category_label, r.difficulty
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            LEFT JOIN recipes r ON r.doc_id = c.doc_id
        """
        params: tuple[str, ...] = ()

        if doc_id is not None:
            sql += " WHERE c.doc_id = ?"
            params = (doc_id,)
        sql += " ORDER BY c.doc_id, c.seq"
        cursor = self._conn.execute(sql, params)

        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break

            batch: list[dict] = []
            for row in rows:
                metadata = {
                    "doc_id": row["doc_id"],
                    "recipe_id": row["doc_id"],
                    "doc_type": row["doc_type"],
                    "recipe_name": row["recipe_name"] or "",
                    "category": row["category"] or "",
                    "category_label": row["category_label"] or "",
                    "difficulty": row["difficulty"],
                    "section": row["section"],
                    "section_title": row["heading"],
                    "sub_section": row["subsection"],
                    "chunk_index": row["seq"],
                    "source_path": row["source_path"],
                    "is_optional": bool(row["optional"]),
                    "content_hash": row["content_hash"],
                }
                batch.append(
                    {
                        "id": row["chunk_id"],
                        "text": row["text"],
                        "embed_text": row["embed_text"],
                        "metadata": {
                            key: value
                            for key, value in metadata.items()
                            if value is not None and value != ""
                        },
                    }
                )

            yield batch

    def list_chunks_by_doc(self, doc_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT seq, section, subsection, heading, text, optional "
            "FROM chunks WHERE doc_id = ? ORDER BY seq",
            (doc_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_recipe_metadata(self) -> list[dict]:
        """给 `RecipeNameIndex` 与评测脚本使用的轻量元数据。"""

        rows = self._conn.execute(
            """
            SELECT r.recipe_id, r.name, r.category, r.category_label,
                   r.difficulty, d.source_path, d.doc_type
            FROM recipes r JOIN documents d ON d.doc_id = r.doc_id
            ORDER BY d.source_path
            """
        )
        return [
            {
                "recipe_id": row["recipe_id"],
                "recipe_name": row["name"],
                "category": row["category"],
                "category_label": row["category_label"],
                "difficulty": row["difficulty"],
                "source_path": row["source_path"],
                "doc_type": row["doc_type"],
            }
            for row in rows
        ]

    def list_recipe_names(self) -> list[str]:
        rows = self._conn.execute("SELECT name FROM recipes")
        return [row[0] for row in rows if row[0]]

    def list_recipe_ingredients(self) -> dict[str, list[str]]:
        """菜谱原料名，供离线拒答判据做「食材命中」证据检查。"""

        result: dict[str, list[str]] = {}

        for row in self._conn.execute("SELECT recipe_id, ingredients_json FROM recipes"):
            try:
                items = json.loads(row["ingredients_json"] or "[]")
            except (TypeError, ValueError):
                items = []

            result[row["recipe_id"]] = [
                item["name"]
                for item in items
                if isinstance(item, dict) and item.get("name")
            ]

        return result

    # ------------------------------------------------------------------ 写

    def replace_document(self, document: ParsedDocument, chunks: list[Chunk]) -> None:
        """替换整份文档：先删旧 chunk，再写文档、菜谱与 chunk。"""

        with self.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (document.doc_id,))
            conn.execute("DELETE FROM recipes WHERE doc_id = ?", (document.doc_id,))

            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, doc_type, source_path, title, content_hash,
                    raw_markdown, imported_at, parse_warnings, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    doc_type = excluded.doc_type,
                    source_path = excluded.source_path,
                    title = excluded.title,
                    content_hash = excluded.content_hash,
                    raw_markdown = excluded.raw_markdown,
                    imported_at = excluded.imported_at,
                    parse_warnings = excluded.parse_warnings,
                    status = excluded.status
                """,
                (
                    document.doc_id,
                    document.doc_type.value,
                    document.source_path,
                    document.title,
                    document.content_hash,
                    document.raw_markdown,
                    document.imported_at.isoformat(sep=" ", timespec="seconds"),
                    json.dumps(
                        [warning.model_dump() for warning in document.warnings],
                        ensure_ascii=False,
                    ),
                    document.status.value,
                ),
            )

            recipe = document.recipe
            if recipe is not None:
                conn.execute(
                    """
                    INSERT INTO recipes (
                        recipe_id, doc_id, name, category, category_label,
                        difficulty, servings_raw, description,
                        ingredients_json, steps_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recipe.recipe_id,
                        document.doc_id,
                        recipe.name,
                        recipe.category,
                        recipe.category_label,
                        recipe.difficulty,
                        recipe.servings_raw,
                        recipe.description,
                        json.dumps(
                            [item.model_dump() for item in recipe.ingredients],
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            [step.model_dump() for step in recipe.steps],
                            ensure_ascii=False,
                        ),
                    ),
                )

            if chunks:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, seq, section, subsection, heading,
                        text, embed_text, content_hash, char_count, optional
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.seq,
                            chunk.section.value,
                            chunk.subsection,
                            chunk.heading,
                            chunk.text,
                            chunk.embed_text,
                            chunk.content_hash,
                            chunk.char_count,
                            int(chunk.optional),
                        )
                        for chunk in chunks
                    ],
                )

    def record_failure(
        self,
        *,
        source_path: str,
        doc_type: DocType,
        error: str,
        raw_markdown: str = "",
    ) -> None:
        """解析失败也要留痕：原文、错误与状态，便于事后定位。"""

        doc_id = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]
        warning = [{"code": "parse_error", "message": error, "line": None}]

        with self.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM recipes WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, doc_type, source_path, title, content_hash,
                    raw_markdown, imported_at, parse_warnings, status
                ) VALUES (?, ?, ?, ?, ?, ?, datetime('now', 'localtime'), ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    raw_markdown = excluded.raw_markdown,
                    parse_warnings = excluded.parse_warnings,
                    status = excluded.status
                """,
                (
                    doc_id,
                    doc_type.value,
                    source_path,
                    source_path.rsplit("/", 1)[-1],
                    "",
                    raw_markdown,
                    json.dumps(warning, ensure_ascii=False),
                    DocStatus.FAILED.value,
                ),
            )

    def delete_missing_sources(self, current_sources: set[str]) -> int:
        """删除已经从数据目录移除的文件，返回删除的文档数。"""

        existing = {
            row[0] for row in self._conn.execute("SELECT source_path FROM documents")
        }
        missing = existing - current_sources
        if not missing:
            return 0

        with self.transaction() as conn:
            conn.executemany(
                "DELETE FROM documents WHERE source_path = ?",
                [(path,) for path in missing],
            )
        return len(missing)

    def list_documents(self) -> list[dict]:
        return [
            dict(row)
            for row in self._conn.execute(
                "SELECT doc_id, doc_type, source_path, title, status FROM documents "
                "ORDER BY source_path"
            )
        ]

    def list_document_hashes(self) -> dict[str, str]:
        return {
            row["doc_id"]: row["content_hash"]
            for row in self._conn.execute(
                "SELECT doc_id, content_hash FROM documents"
            )
        }

    def doc_chunk_ids(self) -> dict[str, set[str]]:
        grouped: dict[str, set[str]] = defaultdict(set)
        for row in self._conn.execute("SELECT doc_id, chunk_id FROM chunks"):
            grouped[row["doc_id"]].add(row["chunk_id"])
        return dict(grouped)

    def doc_chunk_counts(self) -> dict[str, int]:
        return {
            row["doc_id"]: int(row["count"])
            for row in self._conn.execute(
                "SELECT doc_id, COUNT(*) AS count FROM chunks GROUP BY doc_id"
            )
        }

    def clear(self) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM recipes")
            conn.execute("DELETE FROM documents")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteChunkStore:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
