from pathlib import Path

from cookrag.embeddings.embedding_service import EmbeddingService
from cookrag.storage.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[1]   # .../rag_dish
dishes_dir = ROOT / "data" / "dishes"


def main():
    embedder = EmbeddingService()
    vector_store = VectorStore()

    while True:
        question = input("\n请输入检索问题（exit 退出）：")

        if question.strip().lower() == "exit":
            break

        # 1. 查询文本向量化
        query_vector = embedder.embed_query(question)

        # 2. 向量检索
        results = vector_store.search(
            query_embedding=query_vector,
            top_k=5,
        )

        # 3. 展示检索结果
        print("\n检索结果：")

        for index, item in enumerate(results, 1):
            metadata = item["metadata"]

            print(f"\n--- Top {index} ---")
            print(f"菜名：{metadata['recipe_name']}")
            print(f"章节：{metadata['section']}")
            print(f"距离：{item['distance']:.4f}")
            print(f"来源：{metadata['source_path']}")
            print(item["text"])


if __name__ == "__main__":
    main()
