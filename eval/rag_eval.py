from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from domain.handlers import PolicyFaqHandler
from domain.router import FrontDoorRequest, IntentType, RouteDecision
from engine.config import settings
from infra.sqlite_store import SQLiteArbitrationStore
from memory.policy_rag import ingest_knowledge_base, retrieve_policies_hybrid

# 40 colloquial buyer/merchant queries spanning all 8 categories + General + SOPs + Cases
RAG_EVAL_QUERIES: list[dict[str, Any]] = [
    # --- Fresh (6) ---
    {"qid": "Q01", "category": "fresh", "query": "草莓刚签收5小时压烂流汁一半都不能吃了怎么赔", "expected": ["FRESH-1.2", "SOP-DEF-1.4"]},
    {"qid": "Q02", "category": "fresh", "query": "买的冷冻大虾冰袋全化水发臭了商家推给快递不管", "expected": ["FRESH-1.6", "CASE-01"]},
    {"qid": "Q03", "category": "fresh", "query": "大闸蟹收货死了三只而且称重比标的重少了5%正常吗", "expected": ["FRESH-1.7"]},
    {"qid": "Q04", "category": "fresh", "query": "买的冷冻虾仁化冻沥水后缩水一半包冰太厚了", "expected": ["FRESH-1.8"]},
    {"qid": "Q05", "category": "fresh", "query": "快递放菜鸟驿站发短信了我出差3天没取水果全发霉了", "expected": ["FRESH-1.4", "CASE-02"]},
    {"qid": "Q06", "category": "fresh", "query": "车厘子说好JJJ果径结果拿硬币量全是小果个头太小", "expected": ["FRESH-1.9"]},
    # --- Apparel (6) ---
    {"qid": "Q07", "category": "apparel", "query": "大衣上那个塑料防盗扣被我剪了但是没穿出门能七天退吗", "expected": ["APPAREL-1.3", "CASE-05"]},
    {"qid": "Q08", "category": "apparel", "query": "跑鞋鞋头边缘有一点点溢胶而且售前客服答应有瑕疵包运费", "expected": ["APPAREL-1.2", "APPAREL-2.1", "SOP-DEF-1.1"]},
    {"qid": "Q09", "category": "apparel", "query": "买的内裤已经撕开密封包装试了一下不合身想退货", "expected": ["APPAREL-1.5"]},
    {"qid": "Q10", "category": "apparel", "query": "羽绒服穿了两天到处钻绒冒出一大堆毛而且充绒量看着不对", "expected": ["APPAREL-1.8"]},
    {"qid": "Q11", "category": "apparel", "query": "说好100%山羊绒结果水洗标写着聚酯纤维成分造假", "expected": ["APPAREL-1.9"]},
    {"qid": "Q12", "category": "apparel", "query": "运动鞋外面的鞋盒压扁了一角但是鞋子里面是全新的", "expected": ["APPAREL-2.3", "CASE-03", "SOP-DEF-1.5"]},
    # --- Electronics (6) ---
    {"qid": "Q13", "category": "electronics", "query": "手机退回来了快递称重才110克发货是480克怀疑是空包", "expected": ["ELEC-2.1", "CASE-09", "SOP-EVD-2.2"]},
    {"qid": "Q14", "category": "electronics", "query": "笔记本电脑拆开开机联网激活了Windows系统不想要了能退吗", "expected": ["ELEC-1.2", "CASE-10"]},
    {"qid": "Q15", "category": "electronics", "query": "新买的显示器屏幕上有2个暗点没承诺完美屏算质量问题吗", "expected": ["ELEC-1.5", "CASE-11"]},
    {"qid": "Q16", "category": "electronics", "query": "退回来的手机买家没退出Apple ID查找锁商家没法重置", "expected": ["ELEC-2.5", "CASE-12"]},
    {"qid": "Q17", "category": "electronics", "query": "刚买的全新国行手机一查官网早就提前激活过而且电池循环十几次", "expected": ["ELEC-1.6"]},
    {"qid": "Q18", "category": "electronics", "query": "显卡防静电袋封贴撕了金手指都有插拔痕迹买家要无理由退", "expected": ["ELEC-2.3"]},
    # --- Cosmetics (5) ---
    {"qid": "Q19", "category": "cosmetics", "query": "面霜抹完脸红肿起疹子过敏了没去医院开诊断书能拆封退吗", "expected": ["COSM-1.2", "CASE-13"]},
    {"qid": "Q20", "category": "cosmetics", "query": "买的正装护肤品送了两瓶中样退货时小样拆了没寄回怎么扣钱", "expected": ["COSM-1.8", "CASE-08", "GEN-2.3"]},
    {"qid": "Q21", "category": "cosmetics", "query": "保税仓买的进口面霜瓶子上没贴中文标签算三无假货赔十倍吗", "expected": ["COSM-1.7", "CASE-14"]},
    {"qid": "Q22", "category": "cosmetics", "query": "买的三年保质期精华发过来只剩两个月就到期了页面没说临期", "expected": ["COSM-1.3"]},
    {"qid": "Q23", "category": "cosmetics", "query": "口红拆封试了色觉得颜色暗沉拔干不喜欢能七天无理由吗", "expected": ["COSM-1.1", "COSM-1.9"]},
    # --- Home Appliance (4) ---
    {"qid": "Q24", "category": "home_appliance", "query": "空调已经打孔装上墙通电用了三天觉得颜色不好看想退货", "expected": ["APPL-1.2", "CASE-15"]},
    {"qid": "Q25", "category": "home_appliance", "query": "冰箱送过来楼下发现进不去电梯门尺寸没量准运费谁出", "expected": ["APPL-1.4"]},
    {"qid": "Q26", "category": "home_appliance", "query": "买燃气灶拍错天然气和液化气气源了但是售前客服推荐错的", "expected": ["APPL-1.10"]},
    {"qid": "Q27", "category": "home_appliance", "query": "洗衣机不脱水报故障码已经安装好了要品牌售后鉴定单吗", "expected": ["APPL-1.3"]},
    # --- Jewelry & Luxury (4) ---
    {"qid": "Q28", "category": "jewelry_luxury", "query": "昨天买的足金手链今天金价暴跌了一克跌三十块想无理由退", "expected": ["JEWEL-1.1", "CASE-16"]},
    {"qid": "Q29", "category": "jewelry_luxury", "query": "买黄金项链称重比页面标的少了0.1克超出公差怎么补差", "expected": ["JEWEL-1.2"]},
    {"qid": "Q30", "category": "jewelry_luxury", "query": "怀疑买的翡翠不是A货送去国检NGTC复检鉴定费谁来出", "expected": ["JEWEL-1.4"]},
    {"qid": "Q31", "category": "jewelry_luxury", "query": "奢侈品包包上面那个一次性防调包封扣剪断了还能退吗", "expected": ["JEWEL-1.3"]},
    # --- Mother & Baby / Food (3) ---
    {"qid": "Q32", "category": "mother_baby", "query": "奶粉罐子快递摔瘪了一点凹陷但是没漏粉密封完好能仅退款吗", "expected": ["BABY-1.3", "CASE-17"]},
    {"qid": "Q33", "category": "mother_baby", "query": "没拆封的零食包里发现硬塑料异物要按食品安全法赔1000元", "expected": ["BABY-1.2", "CASE-18"]},
    {"qid": "Q34", "category": "mother_baby", "query": "买的真空卤味包装鼓起来胀袋漏气了直接能仅退款吗", "expected": ["BABY-1.4", "SOP-DEF-1.9"]},
    # --- Custom & Virtual (2) ---
    {"qid": "Q35", "category": "custom", "query": "定制刻字的礼物已经按确认稿做出来了买家不想要能退吗", "expected": ["CUST-1.1", "CUST-1.2"]},
    {"qid": "Q36", "category": "custom", "query": "大促付了预售定金后来忘了付尾款定金还能退回来吗", "expected": ["CUST-1.6"]},
    # --- General Promo / Cross-border / Evidence SOP (4) ---
    {"qid": "Q37", "category": "general", "query": "跨店满300减50凑单买了两件只退其中一件主商品应该退多少钱", "expected": ["GEN-2.2", "CASE-07"]},
    {"qid": "Q38", "category": "general", "query": "大促保价期内发现百亿补贴秒杀更便宜为什么不给退差价", "expected": ["GEN-2.4"]},
    {"qid": "Q39", "category": "general", "query": "买家只发了一张微信外部聊天截图和剪辑过的开箱视频能采信吗", "expected": ["SOP-EVD-1.2", "SOP-EVD-1.4"]},
    {"qid": "Q40", "category": "general", "query": "换马甲小号微调地址高频仅退款或者用AI修图P烂果怎么防", "expected": ["SOP-EVD-2.3", "SOP-EVD-2.4", "CASE-20"]},
]


async def _evaluate_config(
    repo: SQLiteArbitrationStore,
    *,
    name: str,
    use_category_filter: bool,
    retrieval_mode: str,
    use_query_rewrite: bool,
    use_rerank: bool,
) -> dict[str, Any]:
    hits_at_3 = 0
    hits_at_5 = 0
    mrr_sum = 0.0
    cross_cat_slots = 0
    total_slots = 0
    latencies_ms: list[float] = []
    retrieved_tokens_list: list[int] = []

    for q in RAG_EVAL_QUERIES:
        cat_arg = q["category"] if use_category_filter else None
        t0 = time.perf_counter()
        results = await retrieve_policies_hybrid(
            repo,
            category=cat_arg,
            query=q["query"],
            top_k=5,
            use_query_rewrite=use_query_rewrite,
            use_rerank=use_rerank,
            retrieval_mode=retrieval_mode,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        ret_ids = [r["clause_id"] for r in results]
        expected_set = set(q["expected"])

        if any(cid in expected_set for cid in ret_ids[:3]):
            hits_at_3 += 1
        if any(cid in expected_set for cid in ret_ids[:5]):
            hits_at_5 += 1

        rr = 0.0
        for rank, cid in enumerate(ret_ids[:5], start=1):
            if cid in expected_set:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # Cross-category pollution: specific-category chunks from OTHER categories leaking into Top-5
        for r in results[:5]:
            total_slots += 1
            if q["category"] != "general" and r["category"] not in (q["category"], "general"):
                cross_cat_slots += 1

        # Top-4 hydrated context token estimate
        top4_chars = sum(len(r.get("hydrated_context", r["content"])) for r in results[:4])
        retrieved_tokens_list.append(max(top4_chars // 2, 1))

    n = len(RAG_EVAL_QUERIES)
    return {
        "config_name": name,
        "recall_at_3": round(hits_at_3 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "cross_category_pollution_rate": round(cross_cat_slots / max(total_slots, 1), 4),
        "avg_latency_ms": round(sum(latencies_ms) / max(n, 1), 2),
        "avg_top4_context_tokens": round(sum(retrieved_tokens_list) / max(n, 1), 1),
    }


async def _evaluate_qa_grounding_and_abstention(repo: SQLiteArbitrationStore) -> dict[str, Any]:
    """
    Evaluate RAG Answer Correctness (key-term coverage), Citation Precision, and Out-of-Scope Abstention Rate
    against eval/datasets/rag_qa_v1.jsonl.
    """
    ds_path = Path("eval/datasets/rag_qa_v1.jsonl")
    if not ds_path.exists():
        return {"available": False}
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    handler = PolicyFaqHandler()

    answerable_total = 0
    answer_term_hits = 0
    citation_correct = 0
    oos_total = 0
    oos_abstained = 0

    for item in rows:
        req = FrontDoorRequest(message=item["query"])
        dec = RouteDecision(
            intent=IntentType.POLICY_FAQ,
            stage_decided="STAGE2_SEMANTIC_CLASSIFIER",
            confidence=0.95,
            risk_tier="L0_INFO",
            hard_flags=[],
            allowed_tools=[],
            target_handler="PolicyFaqHandler",
            extracted_category=item["category"],
            reason="rag_qa_eval",
        )
        res = await handler.execute(req, dec, repo)
        if item["answerable"]:
            answerable_total += 1
            cited = set(res.get("cited_policy_ids") or [])
            if cited & set(item["expected_clauses"]):
                citation_correct += 1
            ans_text = str(res.get("answer", ""))
            must_terms = item.get("must_contain_terms") or []
            if (not res.get("abstained")) and (not must_terms or any(t in ans_text for t in must_terms)):
                answer_term_hits += 1
        else:
            oos_total += 1
            if res.get("abstained") is True:
                oos_abstained += 1

    return {
        "available": True,
        "dataset": str(ds_path),
        "answerable_queries": answerable_total,
        "out_of_scope_queries": oos_total,
        "answer_correctness_rate": round(answer_term_hits / max(answerable_total, 1), 4),
        "citation_accuracy_rate": round(citation_correct / max(answerable_total, 1), 4),
        "abstention_rate_on_oos": round(oos_abstained / max(oos_total, 1), 4),
    }


async def run_rag_ablation_benchmark(
    save_path: str = "eval/reports/latest_rag_benchmark.json",
    live_mode: bool = False,
) -> dict[str, Any]:
    """
    Dedicated 40-Query RAG Retrieval Ablation + 14-Query QA Answer/Citation/Abstention Benchmark.
    Explicitly tags eval_mode ('LIVE_MODEL_API' vs 'MOCK_DETERMINISTIC') in the report.
    """
    prev_mock = settings.mock_llm
    if live_mode:
        settings.mock_llm = False
    eval_mode = "LIVE_MODEL_API" if (not settings.mock_llm and settings.llm_api_key) else "MOCK_DETERMINISTIC"

    kb_dir = Path("data_seed/knowledge_base")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = SQLiteArbitrationStore(str(Path(tmpdir) / "rag_eval.db"))
            await repo.init_schema()
            ingest_summary = await ingest_knowledge_base(repo, kb_dir)
            kb_stats = await repo.get_policy_kb_stats()

            configs = [
                ("1. Pure Vector (无类目过滤)", False, "vector", False, False),
                ("2. Pure BM25 (无类目过滤)", False, "bm25", False, False),
                ("3. Hybrid RRF (无类目过滤)", False, "hybrid", False, False),
                ("4. Hybrid RRF + 类目元数据过滤", True, "hybrid", False, False),
                ("5. Full 4-Stage RAG (改写+过滤+RRF+精排+父子上下文)", True, "hybrid", True, True),
            ]

            ablation_results: list[dict[str, Any]] = []
            for label, use_cat, mode, use_rw, use_rr in configs:
                res = await _evaluate_config(
                    repo,
                    name=label,
                    use_category_filter=use_cat,
                    retrieval_mode=mode,
                    use_query_rewrite=use_rw,
                    use_rerank=use_rr,
                )
                ablation_results.append(res)

            qa_eval = await _evaluate_qa_grounding_and_abstention(repo)
            await repo.close()
    finally:
        settings.mock_llm = prev_mock

    full_kb_tokens = kb_stats["estimated_full_kb_tokens"]
    best = ablation_results[-1]
    token_savings_rate = round(1.0 - (best["avg_top4_context_tokens"] / max(full_kb_tokens, 1)), 4)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_mode": eval_mode,
        "total_eval_queries": len(RAG_EVAL_QUERIES),
        "ingest_summary": ingest_summary,
        "knowledge_base_stats": kb_stats,
        "context_efficiency": {
            "full_kb_prompt_tokens": full_kb_tokens,
            "rag_top4_hydrated_tokens": best["avg_top4_context_tokens"],
            "token_savings_rate": token_savings_rate,
        },
        "qa_grounding_and_abstention": qa_eval,
        "ablation_table": ablation_results,
    }

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run against configured real LLM/Embedding API instead of MOCK_LLM")
    args = parser.parse_args()
    rep = asyncio.run(run_rag_ablation_benchmark(live_mode=args.live))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
