"""本地 BGE-M3 稠密编码，使用固定的 Xenova INT8 ONNX 导出。"""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers

from myagent.corpus import PROJECT_ROOT
from myagent.dense import normalize_vectors


MODEL_DIR = PROJECT_ROOT / "models" / "bge-m3"
REVISION = "4de13258303883538bd53b696b452bf8099f0858"
FILES = {
    "model_int8.onnx": "a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6",
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
}
DIMENSION = 1024
MAX_LENGTH = 8192
BATCH_SIZE = 4
ENCODING = {
    "model": "Xenova/bge-m3",
    "revision": REVISION,
    "files": FILES,
    "pooling": "CLS",
    "dimension": DIMENSION,
    "max_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "onnxruntime": ort.__version__,
    "tokenizers": tokenizers.__version__,
}


class BgeEncoder:
    def __init__(self, model_dir: Path = MODEL_DIR):
        for name, expected in FILES.items():
            path = model_dir / name
            with path.open("rb") as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"模型文件与指定版本不符：{path}")
        self.tokenizer = tokenizers.Tokenizer.from_file(str(model_dir / "tokenizer.json")).compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(model_dir / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [node.name for node in self.session.get_inputs()]

    def tokenize(self, text: str) -> list[int]:
        if not text.strip():
            raise ValueError("编码文本不能为空")
        ids = self.tokenizer.encode(text).ids
        if len(ids) > MAX_LENGTH:
            raise ValueError(f"输入有 {len(ids)} 个 token，超过 {MAX_LENGTH} 的上限")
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
        # 导出模型返回每个 token 的隐藏状态。BGE-M3 稠密表示取首个 token。
        hidden = self.session.run(["last_hidden_state"], feed)[0]
        if hidden.shape != (len(rows), width, DIMENSION):
            raise ValueError(f"BGE-M3 输出形状异常：{hidden.shape}")
        return normalize_vectors(hidden[:, 0, :])
