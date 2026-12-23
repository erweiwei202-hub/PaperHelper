"""旧模块路径到新包结构的兼容映射。"""

from __future__ import annotations

import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType


MODULE_ALIASES = {
    "myagent.agent_cli": "myagent.cli.agent",
    "myagent.agent_context": "myagent.agent.context",
    "myagent.agent_eval": "myagent.evaluation.agent_eval",
    "myagent.agent_store": "myagent.agent.store",
    "myagent.agent_usage": "myagent.agent.usage",
    "myagent.bge": "myagent.retrieval.bge",
    "myagent.bge_smoke": "myagent.experiments.benchmarks.bge_smoke",
    "myagent.bm25": "myagent.retrieval.bm25",
    "myagent.chunk_compare": "myagent.corpus.compare",
    "myagent.chunk_store": "myagent.corpus.chunk_store",
    "myagent.chunking": "myagent.corpus.chunking",
    "myagent.client": "myagent.llm.client",
    "myagent.dense": "myagent.retrieval.dense",
    "myagent.dense_batch": "myagent.experiments.retrieval.dense_batch",
    "myagent.diagnostics": "myagent.retrieval.diagnostics",
    "myagent.evidence_review": "myagent.evaluation.evidence_review",
    "myagent.facet_eval": "myagent.evaluation.facet_eval",
    "myagent.faiss_benchmark": "myagent.experiments.benchmarks.faiss_benchmark",
    "myagent.formal_analysis": "myagent.experiments.formal.analysis",
    "myagent.formal_evidence": "myagent.experiments.formal.evidence",
    "myagent.hybrid": "myagent.retrieval.hybrid",
    "myagent.hybrid_batch": "myagent.experiments.retrieval.hybrid_batch",
    "myagent.interactive": "myagent.chat.interactive",
    "myagent.label_freeze": "myagent.evaluation.label_freeze",
    "myagent.label_rescore": "myagent.evaluation.label_rescore",
    "myagent.nano_cc_adapter": "myagent.llm.nano_cc_adapter",
    "myagent.paper_agent": "myagent.agent.runner",
    "myagent.pilot_evidence": "myagent.experiments.pilot.evidence",
    "myagent.pilot_label_corrections": "myagent.experiments.pilot.label_corrections",
    "myagent.pilot_matrix": "myagent.experiments.pilot.matrix",
    "myagent.query_rewrite": "myagent.retrieval.query_rewrite",
    "myagent.question_bank": "myagent.evaluation.question_bank",
    "myagent.replay": "myagent.chat.replay",
    "myagent.rerank": "myagent.retrieval.rerank",
    "myagent.rerank_batch": "myagent.experiments.retrieval.rerank_batch",
    "myagent.rerank_validation": "myagent.experiments.retrieval.rerank_validation",
    "myagent.retrieval_batch": "myagent.experiments.retrieval.batch",
    "myagent.retrieval_strategy": "myagent.retrieval.strategy",
    "myagent.review_common": "myagent.common.review_common",
    "myagent.review_pool": "myagent.evaluation.review_pool",
    "myagent.review_semantic": "myagent.evaluation.review_semantic",
    "myagent.runtime": "myagent.common.runtime",
    "myagent.safety": "myagent.common.safety",
    "myagent.scoring_report": "myagent.evaluation.scoring_report",
    "myagent.search": "myagent.retrieval.search",
    "myagent.session": "myagent.chat.session",
    "myagent.t14_demo": "myagent.experiments.retrieval.t14_demo",
    "myagent.toy_bm25": "myagent.retrieval.toy_bm25",
    "myagent.trace": "myagent.chat.trace",
    "myagent.validation_analysis": "myagent.experiments.formal.validation_analysis",
    "myagent.validation_plan": "myagent.experiments.formal.validation_plan",
    "myagent.validation_revision": "myagent.experiments.formal.validation_revision",
    "myagent.vector_store": "myagent.retrieval.vector_store",
}


class _AliasLoader(Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = importlib.import_module(self.target)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module: ModuleType) -> None:
        return None


class _AliasFinder(MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        target_name = MODULE_ALIASES.get(fullname)
        if target_name is None:
            return None
        return ModuleSpec(fullname, _AliasLoader(target_name))


def install_module_aliases() -> None:
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
