from pathlib import Path
from tqdm import tqdm

from cookrag.ingestion.chunker import chunk_recipe
from cookrag.embeddings.embedding_service import EmbeddingService
from cookrag.storage.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]  # .../rag_dish
dishes_dir = ROOT / "data" / "dishes"


def build_index():
    # 1. 扫描 Markdown 文件
    md_files = sorted(dishes_dir.rglob("*.md"))

    print(f"发现 {len(md_files)} 个 Markdown 文件")

    # 2. 解析并切分
    all_chunks = []

    for file_path in tqdm(md_files, desc="Chunking"):

        try:
            chunks = chunk_recipe(
                file_path,
                dishes_dir,
            )
            all_chunks.extend(chunks)

        except Exception as e:
            print(f"\n解析失败：{file_path}")
            print(f"错误：{e}")

    print(f"\n共生成 {len(all_chunks)} 个 Chunk")

    if not all_chunks:
        print("没有可用于向量化的内容")
        return

    # 3. 初始化 Embedding
    embedder = EmbeddingService(
        model_name="BAAI/bge-m3",
        batch_size=8,
        max_length=1024,
    )

    # 4. 初始化向量数据库
    vector_store = VectorStore(persist_dir=str(ROOT / "data" / "chroma"))

    # 5. 批量向量化并入库
    batch_size = 32

    for start in tqdm(
            range(0, len(all_chunks), batch_size),
            desc="Embedding & Indexing",
    ):
        batch = all_chunks[start:start + batch_size]

        texts = [chunk.text for chunk in batch]

        embeddings = embedder.embed_documents(texts)

        ids = [chunk.id for chunk in batch]

        metadatas = [chunk.metadata for chunk in batch]

        vector_store.upsert(
            ids=ids,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    print("\n向量索引构建完成！")
    print(f"菜谱文件数：{len(md_files)}")
    print(f"Chunk 数量：{len(all_chunks)}")
    print(f"向量数据库记录数：{vector_store.count()}")


if __name__ == "__main__":
    build_index()
