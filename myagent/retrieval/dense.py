"""用 FAISS 对编码好的论文块和查询做余弦相似度检索。"""

from collections.abc import Sequence

import faiss
import numpy as np


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """复制后按行归一化，避免修改调用方保存的模型输出。"""
    matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("向量必须是非空二维矩阵")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("向量范数必须为有限正数")
    matrix /= norms
    return matrix


class DenseIndex:
    """按加入顺序保留块 ID，默认用精确内积搜索。"""

    def __init__(self, chunk_ids: Sequence[str], vectors: np.ndarray):
        matrix = normalize_vectors(vectors)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._bind(chunk_ids, index)

    @classmethod
    def from_bytes(cls, chunk_ids: Sequence[str], data: bytes) -> "DenseIndex":
        index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
        if not isinstance(index, faiss.IndexFlatIP):
            raise ValueError("索引类型必须是 FAISS IndexFlatIP")
        instance = cls.__new__(cls)
        instance._bind(chunk_ids, index)
        return instance

    def _bind(self, chunk_ids: Sequence[str], index: faiss.IndexFlatIP) -> None:
        self.chunk_ids = tuple(chunk_ids)
        if len(self.chunk_ids) != index.ntotal:
            raise ValueError("每行向量必须对应一个块 ID")
        if any(not isinstance(key, str) or not key.strip() for key in self.chunk_ids):
            raise ValueError("块 ID 必须是非空字符串")
        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise ValueError("块 ID 不能重复")
        self.index = index

    def search(self, query: np.ndarray, limit: int = 20) -> list[tuple[str, float]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("返回条数必须是正整数")
        query = np.asarray(query)
        if query.shape != (self.index.d,):
            raise ValueError(f"需要一个 {self.index.d} 维查询向量")
        normalized = normalize_vectors(query[None, :])
        scores, positions = self.index.search(normalized, min(limit, self.index.ntotal))
        return [
            (self.chunk_ids[position], float(score))
            for position, score in zip(positions[0], scores[0])
        ]
