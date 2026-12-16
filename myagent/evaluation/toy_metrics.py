"""五组玩具排名的手算核对报告。"""

from __future__ import annotations

from typing import Any

from myagent.corpus import PROJECT_ROOT
from myagent.evaluation.metrics import ideal_dcg_at_k, score_ranking


DEFAULT_TOY_METRICS_PATH = PROJECT_ROOT / "data" / "t10_toy_metrics.json"


def toy_graded_pool() -> dict[str, int]:
    """10 个相关块（1 个 2 级、9 个 1 级）与 15 个 0 级无关块。"""
    pool = {"rel-1": 2}
    for index in range(2, 11):
        pool[f"rel-{index}"] = 1
    for index in range(1, 16):
        pool[f"irr-{index}"] = 0
    return pool


def build_toy_metrics_report() -> dict[str, Any]:
    pool = toy_graded_pool()
    gold_ids = ["rel-1"]
    cases = [
        {
            "name": "首位命中",
            "description": "原标注块 rel-1（2 级）排第 1，其余为无关块。",
            "predictions": ["rel-1", "irr-1", "irr-2", "irr-3", "irr-4"],
            "gold_ids": gold_ids,
        },
        {
            "name": "第五位命中",
            "description": "原标注块 rel-1 排第 5，命中但折损为 log2(6)。",
            "predictions": ["irr-1", "irr-2", "irr-3", "irr-4", "rel-1"],
            "gold_ids": gold_ids,
        },
        {
            "name": "多段相关",
            "description": (
                "10 个相关块中前五取到 2 个（rel-1 为 2 级、rel-2 为 1 级），"
                "含原标注，Hit@5=1、Recall@5=20%。"
            ),
            "predictions": ["rel-1", "rel-2", "irr-1", "irr-2", "irr-3"],
            "gold_ids": gold_ids,
        },
        {
            "name": "空结果",
            "description": "没有返回任何候选，作为有效未命中计入分母。",
            "predictions": [],
            "gold_ids": gold_ids,
        },
        {
            "name": "重复 ID",
            "description": (
                "rel-1 在第 1、2 名重复出现；分子与收益只计一次，"
                "第 2 名重复项收益为 0。"
            ),
            "predictions": ["rel-1", "rel-1", "irr-1", "irr-2", "irr-3"],
            "gold_ids": gold_ids,
        },
    ]
    report_cases = []
    for case in cases:
        metrics = score_ranking(
            case["predictions"], case["gold_ids"], pool, k=5
        )
        report_cases.append(
            {
                "name": case["name"],
                "description": case["description"],
                "predictions": case["predictions"],
                "gold_ids": case["gold_ids"],
                "metrics": metrics,
            }
        )
    return {
        "schema_version": 1,
        "task": "D03 T10",
        "relevant_pool_size": sum(
            1 for grade in pool.values() if grade >= 1
        ),
        "irrelevant_pool_size": sum(
            1 for grade in pool.values() if grade == 0
        ),
        "ideal_dcg_at_5": ideal_dcg_at_k(pool, 5),
        "pool": pool,
        "cases": report_cases,
    }


def format_toy_metrics_report(report: dict[str, Any]) -> str:
    lines = [
        f"检索指标玩具手算完成：{report['relevant_pool_size']} 个相关块，"
        f"{report['irrelevant_pool_size']} 个无关块，"
        f"理想前五 DCG={report['ideal_dcg_at_5']:.6f}"
    ]
    for case in report["cases"]:
        metrics = case["metrics"]
        lines.append(
            f"{case['name']}：Hit@5={metrics['hit_at_5']:.2f}，"
            f"Recall@5={metrics['recall_at_5'] * 100:.2f}%，"
            f"nDCG@5={metrics['ndcg_at_5']:.6f}"
        )
    return "\n".join(lines)
