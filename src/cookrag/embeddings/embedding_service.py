import torch
from FlagEmbedding import BGEM3FlagModel


class EmbeddingService:
    """BGE-M3 文本向量化服务。"""

    def __init__(
            self,
            model_name: str = "BAAI/bge-m3",
            batch_size: int = 8,
            max_length: int = 1024,
    ):
        self.batch_size = batch_size
        self.max_length = max_length

        # 有 CUDA 时使用 FP16，减少显存占用
        use_fp16 = torch.cuda.is_available()

        self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16, )

    def embed_documents(
            self,
            texts: list[str],
    ) -> list[list[float]]:
        """批量将文档转换成向量。"""

        if not texts:
            return []

        result = self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )

        return result["dense_vecs"].tolist()

    def embed_query(self, text: str) -> list[float]:
        """将用户查询转换成向量。"""

        return self.embed_documents([text])[0]
