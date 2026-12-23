"""在项目块库规模下，比较预编码向量的单条查询耗时。"""

import os
from time import perf_counter_ns

if __name__ == "__main__":
    # 只约束本次基准进程，且在数值库加载前生效。
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import faiss
import numpy as np

from myagent.chunk_store import load_chunk_records
from myagent.dense import DenseIndex, normalize_vectors


DIMENSION = 384
TOP_K = 20
QUERY_COUNT = 200
SEED = 20261220


def main() -> None:
    faiss.omp_set_num_threads(1)
    chunk_ids = [row["chunk_id"] for row in load_chunk_records()]
    if len(chunk_ids) < TOP_K:
        raise ValueError("块库小于本次实验的 Top K")
    rng = np.random.default_rng(SEED)
    raw = rng.standard_normal((len(chunk_ids), DIMENSION), dtype=np.float32)
    queries = normalize_vectors(
        rng.standard_normal((QUERY_COUNT, DIMENSION), dtype=np.float32)
    )
    matrix = normalize_vectors(raw)
    exact = DenseIndex(chunk_ids, raw)
    graph = faiss.IndexHNSWFlat(DIMENSION, 16, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 100
    started = perf_counter_ns()
    graph.add(matrix)
    build_ms = (perf_counter_ns() - started) / 1e6
    graph.hnsw.efSearch = 64

    def numpy_top_k(query: np.ndarray) -> np.ndarray:
        scores = matrix @ query[0]
        selected = np.argpartition(-scores, TOP_K - 1)[:TOP_K]
        return selected[np.argsort(-scores[selected])]

    methods = {
        "NumPy": numpy_top_k,
        "FAISS FlatIP": lambda q: exact.index.search(q, TOP_K)[1][0],
        "FAISS HNSW": lambda q: graph.search(q, TOP_K)[1][0],
    }
    names = list(methods)
    elapsed = {name: [] for name in names}
    overlap = {name: [] for name in names}
    for query in queries[:20]:
        for search in methods.values():
            search(query[None, :])

    # 轮换顺序，计时仅覆盖单次搜索与有序 Top K 提取。
    for i, query in enumerate(queries):
        batch = query[None, :]
        results = {}
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            search = methods[name]
            started = perf_counter_ns()
            positions = search(batch)
            elapsed[name].append((perf_counter_ns() - started) / 1e6)
            results[name] = set(positions.tolist())
        for name in names:
            overlap[name].append(len(results[name] & results["NumPy"]) / TOP_K)

    print(f"模拟向量 {len(matrix)} × {DIMENSION}，单线程，{QUERY_COUNT} 次单查询，种子 {SEED}")
    print(f"HNSW 建图 {build_ms:.1f} ms，M=16，efConstruction=100，efSearch=64")
    for name in names:
        median, p95 = np.percentile(elapsed[name], [50, 95])
        print(
            f"{name}：P50 {median:.4f} ms，P95 {p95:.4f} ms，"
            f"与 NumPy 的 Top {TOP_K} 平均重合率 {np.mean(overlap[name]):.2%}"
        )


if __name__ == "__main__":
    main()
