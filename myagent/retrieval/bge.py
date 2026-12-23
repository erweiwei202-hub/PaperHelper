"""本地 BGE-M3 稠密编码，使用固定的 Xenova INT8 ONNX 导出。"""

import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers

from myagent.corpus import PROJECT_ROOT
from myagent.retrieval.dense import normalize_vectors


MODEL_NAME = "Xenova/bge-m3"
MODEL_DIR = PROJECT_ROOT / "models" / "bge-m3"
REVISION = "4de13258303883538bd53b696b452bf8099f0858"
FILES = {
    "model_int8.onnx": "a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6",
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
}
DIMENSION = 1024
MAX_LENGTH = 8192
BATCH_SIZE = 4
INTRA_OP_THREADS = max(1, min(8, os.cpu_count() or 4))
ENCODING = {
    "model": MODEL_NAME,
    "revision": REVISION,
    "files": FILES,
    "pooling": "CLS",
    "pooling_rule": "last_hidden_state[:, 0, :]",
    "dimension": DIMENSION,
    "max_length": MAX_LENGTH,
    "truncation": "输入超过 max_length 时报错，不静默截断",
    "batch_size": BATCH_SIZE,
    "onnxruntime": ort.__version__,
    "tokenizers": tokenizers.__version__,
}


def _retry_hint(name: str) -> str:
    if name == "model_int8.onnx":
        return (
            "若已有按序编号的 parts/*.bin 分片，请运行 "
            "`python -m myagent bge-smoke --assemble-parts` 重建；"
            f"否则重新获取 {MODEL_NAME} revision {REVISION} 的权重后重试。"
        )
    return (
        f"请重新获取 {MODEL_NAME} revision {REVISION} 的 {name} "
        "后重试。"
    )


def verify_model_file(path: Path, expected_sha256: str) -> dict[str, object]:
    """校验固定模型文件，并在缺失或损坏时给出可执行的重试方式。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"缺少 BGE-M3 模型文件：{path}。{_retry_hint(path.name)}"
        )
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"BGE-M3 模型文件摘要不符：{path}。"
            f"期望 {expected_sha256}，实际 {actual}。"
            f"文件可能损坏或版本错误；{_retry_hint(path.name)}"
        )
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": actual,
    }


def assemble_weight_parts(
    model_dir: Path,
    *,
    expected_sha256: str = FILES["model_int8.onnx"],
    destination: Path | None = None,
) -> dict[str, object]:
    """按文件名顺序合并权重分片，摘要通过后才原子发布最终文件。"""
    model_dir = Path(model_dir)
    parts = sorted((model_dir / "parts").glob("*.bin"))
    if not parts:
        raise FileNotFoundError(
            f"缺少 BGE-M3 权重分片目录或分片：{model_dir / 'parts'}。"
            "请先恢复 parts/000.bin 等分片后重试。"
        )
    target = Path(destination) if destination else model_dir / "model_int8.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".assembling")
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with temporary.open("wb") as output:
            for part in parts:
                with part.open("rb") as source:
                    while block := source.read(8 * 1024 * 1024):
                        output.write(block)
                        digest.update(block)
                        byte_count += len(block)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                "BGE-M3 权重分片重组后的 SHA-256 摘要不符："
                f"期望 {expected_sha256}，实际 {actual}。"
                "请核对全部分片完整且顺序正确后重试。"
            )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(target),
        "shard_count": len(parts),
        "byte_count": byte_count,
        "sha256": actual,
    }


class BgeEncoder:
    def __init__(self, model_dir: Path = MODEL_DIR):
        model_dir = Path(model_dir)
        self.files = {
            name: verify_model_file(model_dir / name, expected)
            for name, expected in FILES.items()
        }
        self.tokenizer = tokenizers.Tokenizer.from_file(
            str(model_dir / "tokenizer.json")
        ).compile()
        self.cls_token_id = self.tokenizer.token_to_id("<s>")
        if self.cls_token_id is None:
            raise ValueError(
                "BGE-M3 分词器缺少 CLS token `<s>`。"
                "请恢复固定版本的 tokenizer.json 后重试。"
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = INTRA_OP_THREADS
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.intra_op_threads = INTRA_OP_THREADS
        try:
            self.session = ort.InferenceSession(
                str(model_dir / "model_int8.onnx"),
                options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:
            raise ValueError(
                f"BGE-M3 模型加载失败：{error}。"
                "请核对权重与 ONNX Runtime 版本后重试。"
            ) from error
        self.inputs = [node.name for node in self.session.get_inputs()]
        self.outputs = [node.name for node in self.session.get_outputs()]
        missing_inputs = {"input_ids", "attention_mask"}.difference(self.inputs)
        if missing_inputs:
            raise ValueError(
                "BGE-M3 输入名异常，缺少："
                f"{sorted(missing_inputs)}。请核对固定导出后重试。"
            )
        if "last_hidden_state" not in self.outputs:
            raise ValueError(
                "BGE-M3 输出名异常："
                f"{self.outputs}，缺少 last_hidden_state。"
                "请核对固定导出后重试。"
            )

    def tokenize(self, text: str) -> list[int]:
        if not text.strip():
            raise ValueError("编码文本不能为空")
        ids = self.tokenizer.encode(text).ids
        if len(ids) > MAX_LENGTH:
            raise ValueError(f"输入有 {len(ids)} 个 token，超过 {MAX_LENGTH} 的上限")
        if not ids or ids[0] != self.cls_token_id:
            raise ValueError(
                "BGE-M3 分词结果首 token 不是 CLS，不能按约定池化。"
                "请核对固定 tokenizer.json 后重试。"
            )
        return ids

    def encode(self, rows: list[list[int]]) -> np.ndarray:
        width = max(len(row) for row in rows)
        ids = np.full((len(rows), width), self.tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = np.zeros_like(ids)
        for position, row in enumerate(rows):
            ids[position, :len(row)] = row
            mask[position, :len(row)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        # 导出模型只返回每个 token 的隐藏状态；BGE-M3 稠密表示取 CLS 位。
        hidden = self.session.run(["last_hidden_state"], feed)[0]
        if hidden.shape != (len(rows), width, DIMENSION):
            raise ValueError(
                f"BGE-M3 输出形状异常：{hidden.shape}，"
                f"期望 ({len(rows)}, {width}, {DIMENSION})。"
                "请核对固定导出并重试。"
            )
        dense = hidden[:, 0, :]
        if not np.isfinite(dense).all():
            raise ValueError(
                "BGE-M3 输出含非有限值。请核对模型文件完整性与 "
                "ONNX Runtime 推理结果后重试。"
            )
        try:
            return normalize_vectors(dense)
        except ValueError as error:
            raise ValueError(
                f"BGE-M3 输出向量无效：{error}。"
                "请核对模型文件与输入长度后重试。"
            ) from error
