"""导入流水线：扫描 → 哈希比对 → 解析 → 写 SQLite。

这一层不碰 Chroma。事实层写完之后，再由 `scripts/index.py` 从 SQLite 重建向量库。
这样「幂等」只有一个实现点，重建也只有一个入口。
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from cookrag.ingestion.chunker import build_chunks
from cookrag.ingestion.markdown_parser import parse_document
from cookrag.schemas.recipe import DocStatus, DocType
from cookrag.storage.sqlite_store import SQLiteChunkStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

SKIP_DIRS = ("template",)


@dataclass
class IngestResult:
    status: str  # added / updated / skipped / failed
    chunks: int = 0
    warnings: int = 0


@dataclass
class IngestReport:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    removed: int = 0
    templates: int = 0
    chunks: int = 0
    warnings: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def documents(self) -> int:
        return self.added + self.updated + self.skipped

    def summary_lines(self) -> list[str]:
        lines = [
            f"扫描文件：{self.scanned}（跳过模板 {self.templates}）",
            f"新增 {self.added} / 更新 {self.updated} / 跳过 {self.skipped} / 失败 {self.failed}",
            f"写入 chunk：{self.chunks}，解析告警：{self.warnings}",
        ]
        if self.removed:
            lines.append(f"清理已删除文件：{self.removed}")
        return lines


def discover_documents(data_dir: Path) -> list[tuple[Path, str, DocType]]:
    """发现可导入的 Markdown。返回 [(绝对路径, source_path, 类型)]。"""

    data_dir = Path(data_dir)
    found: list[tuple[Path, str, DocType]] = []

    dishes_dir = data_dir / "dishes"
    if dishes_dir.is_dir():
        for path in sorted(dishes_dir.rglob("*.md")):
            relative = path.relative_to(dishes_dir)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            found.append((path, relative.as_posix(), DocType.RECIPE))

    tips_dir = data_dir / "tips"
    if tips_dir.is_dir():
        for path in sorted(tips_dir.rglob("*.md")):
            relative = path.relative_to(tips_dir)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            found.append((path, f"tips/{relative.as_posix()}", DocType.TIP))

    return found


def count_templates(data_dir: Path) -> int:
    dishes_dir = Path(data_dir) / "dishes"
    if not dishes_dir.is_dir():
        return 0
    return sum(
        1
        for path in dishes_dir.rglob("*.md")
        if any(part in SKIP_DIRS for part in path.relative_to(dishes_dir).parts)
    )


def ingest_file(
    store: SQLiteChunkStore,
    path: Path,
    source_path: str,
    doc_type: DocType,
    *,
    force: bool = False,
) -> IngestResult:
    """导入单个文件。内容哈希未变且上次成功时直接跳过。"""

    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        store.record_failure(
            source_path=source_path, doc_type=doc_type, error=f"读取失败：{error}"
        )
        return IngestResult(status="failed")

    content_hash = hashlib.sha256(text.replace("\ufeff", "").encode("utf-8")).hexdigest()
    existing = store.get_document(source_path)

    if (
        existing
        and existing["content_hash"] == content_hash
        and existing["status"] != DocStatus.FAILED.value
        and not force
    ):
        return IngestResult(status="skipped")

    try:
        document = parse_document(text, source_path=source_path, doc_type=doc_type)
        chunks = build_chunks(document)
        store.replace_document(document, chunks)
    except Exception as error:  # noqa: BLE001 - 单文件失败不应中断整批导入
        store.record_failure(
            source_path=source_path,
            doc_type=doc_type,
            error=f"{type(error).__name__}: {error}",
            raw_markdown=text,
        )
        return IngestResult(status="failed")

    status = "added" if existing is None else "updated"
    return IngestResult(
        status=status,
        chunks=len(chunks),
        warnings=len(document.warnings),
    )


def ingest_all(
    store: SQLiteChunkStore,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    force: bool = False,
    limit: int | None = None,
    progress: bool = True,
) -> IngestReport:
    """导入整个数据目录。`template/` 会被跳过，`tips/` 不存在时自动略过。"""

    data_dir = Path(data_dir)
    report = IngestReport(templates=count_templates(data_dir))

    documents = discover_documents(data_dir)
    if limit:
        documents = documents[:limit]

    report.scanned = len(documents)

    iterator: Iterable[tuple[Path, str, DocType]] = documents
    if progress and documents:
        from tqdm import tqdm

        iterator = tqdm(documents, desc="Ingesting", unit="doc")

    for path, source_path, doc_type in iterator:
        result = ingest_file(store, path, source_path, doc_type, force=force)

        setattr(report, result.status, getattr(report, result.status) + 1)
        report.chunks += result.chunks
        report.warnings += result.warnings

        if result.status == "failed":
            report.failures.append((source_path, "见 documents.parse_warnings"))

    report.removed = store.delete_missing_sources({item[1] for item in documents})

    return report
