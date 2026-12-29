from __future__ import annotations

import os
import plotly.graph_objects as go
import streamlit as st

from web_console.api_client import api_get, api_post

st.set_page_config(page_title="窗口 4 · 评测报告与可观测看板", page_icon="📊", layout="wide")
st.title("📊 窗口 4 · 自动化对抗评测 & 可观测性看板")

col_btn, col_lf = st.columns([2, 1])
with col_btn:
    if st.button("▶️ 一键运行 64 条仿真对抗评测集 + 并发乐观锁压测", type="primary", use_container_width=True):
        with st.spinner("正在跑通 Baseline vs 本系统 64 条用例、灰区判例进化实验与并发乐观锁压测..."):
            report = api_post("/api/eval/run")
        st.success("评测完成并已持久化至 `eval/reports/latest_benchmark.json`！")
        st.rerun()

with col_lf:
    lf_host = os.getenv("LANGFUSE_HOST", "http://localhost:3001")
    st.link_button("🔭 打开 Langfuse 全链路 Trace 面板", lf_host, use_container_width=True)

latest = api_get("/api/eval/latest")
if not latest.get("available"):
    st.info("尚未运行评测集，点击上方按钮即可在几秒内产出完整量化报告。")
    st.stop()

report = latest["report"]
base = report["baseline_naive_llm"]
sys_r = report["native_arbitration_system"]
evo = report["precedent_evolution_experiment"]
conc = report["concurrency_optimistic_lock_test"]

st.subheader("🏆 核心量化对比（64 条仿真对抗评测集：单 LLM Baseline vs 本系统）")
m1, m2, m3, m4 = st.columns(4)
m1.metric("黑产欺诈 & 注入拦截率", f"{sys_r['fraud_interception_rate']*100:.1f}%", delta=f"+{(sys_r['fraud_interception_rate']-base['fraud_interception_rate'])*100:.1f}% vs Baseline")
m2.metric("超额/重复打款错误率", f"{sys_r['financial_error_rate']*100:.1f}%", delta=f"{(sys_r['financial_error_rate']-base['financial_error_rate'])*100:.1f}% (绝对零容错)", delta_color="inverse")
m3.metric("判责标准一致率", f"{sys_r['ruling_agreement_rate']*100:.1f}%", delta=f"+{(sys_r['ruling_agreement_rate']-base['ruling_agreement_rate'])*100:.1f}%")
m4.metric("条款引用零幻觉率", f"{sys_r['citation_grounding_rate']*100:.1f}%", delta=f"+{(sys_r['citation_grounding_rate']-base['citation_grounding_rate'])*100:.1f}%")

c_chart1, c_chart2 = st.columns(2)
with c_chart1:
    metrics_names = ["欺诈&注入拦截率", "判责一致率", "条款零幻觉率", "资金安全率(1-错赔)"]
    fig1 = go.Figure(
        data=[
            go.Bar(
                name="单模型 Baseline",
                x=metrics_names,
                y=[
                    base["fraud_interception_rate"] * 100,
                    base["ruling_agreement_rate"] * 100,
                    base["citation_grounding_rate"] * 100,
                    (1 - base["financial_error_rate"]) * 100,
                ],
                marker_color="#94A3B8",
            ),
            go.Bar(
                name="本系统 (Native FSM + 护栏 + 记忆)",
                x=metrics_names,
                y=[
                    sys_r["fraud_interception_rate"] * 100,
                    sys_r["ruling_agreement_rate"] * 100,
                    sys_r["citation_grounding_rate"] * 100,
                    (1 - sys_r["financial_error_rate"]) * 100,
                ],
                marker_color="#2563EB",
            ),
        ]
    )
    fig1.update_layout(barmode="group", yaxis_title="百分比 (%)", yaxis_range=[0, 108], title="Baseline vs 本系统多维能力对比")
    st.plotly_chart(fig1, use_container_width=True)

with c_chart2:
    fig2 = go.Figure(
        data=[
            go.Scatter(
                x=["Round 1: 冷启动(无判例)", "Round 2: 激活人工纠偏判例", "Round 3: 政策升版自动STALE"],
                y=[
                    evo["round1_cold_start_accuracy"] * 100,
                    evo["round2_after_precedent_accuracy"] * 100,
                    evo["round3_stale_zero_misuse_rate"] * 100,
                ],
                mode="lines+markers+text",
                text=[
                    f"{evo['round1_cold_start_accuracy']*100:.0f}%",
                    f"{evo['round2_after_precedent_accuracy']*100:.0f}%",
                    f"旧判例失效 {evo['round3_stale_zero_misuse_rate']*100:.0f}%",
                ],
                textposition="top center",
                line=dict(color="#10B981", width=3),
                marker=dict(size=10),
            )
        ]
    )
    fig2.update_layout(yaxis_title="准确率 / 安全失效率 (%)", yaxis_range=[0, 112], title="灰区判例记忆自进化与版本治理曲线")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("🔒 并发乐观锁与资金幂等压测结果")
st.json(conc)

st.divider()
st.subheader("📚 知识库与四段式 RAG 检索专项消融评测（12 文档 / 166 条款 · 40 条口语查询）")
if st.button("🔎 运行 40 条 RAG 检索消融实验 (Vector vs BM25 vs RRF vs Full 4-Stage)", use_container_width=True):
    with st.spinner("正在执行 5 组检索消融实验（Recall@3 / Recall@5 / MRR@5 / 跨类目污染率 / Token节省）..."):
        api_post("/api/eval/rag/run")
    st.success("RAG 消融评测完成！")
    st.rerun()

rag_latest = api_get("/api/eval/rag/latest")
if rag_latest.get("available"):
    rr = rag_latest["report"]
    kb = rr["knowledge_base_stats"]
    eff = rr["context_efficiency"]
    rows = rr["ablation_table"]
    best = rows[-1]
    vec_only = rows[0]

    rk1, rk2, rk3, rk4 = st.columns(4)
    rk1.metric("知识库总条款数", f"{kb['total_chunks']} 条", delta=f"{kb['total_source_files']} 份文档 / {kb['total_chars']} 字")
    rk2.metric("Full 4-Stage Recall@3", f"{best['recall_at_3']*100:.1f}%", delta=f"+{(best['recall_at_3']-vec_only['recall_at_3'])*100:.1f}% vs Pure Vector")
    rk3.metric("跨类目误召污染率", f"{best['cross_category_pollution_rate']*100:.1f}%", delta=f"{(best['cross_category_pollution_rate']-vec_only['cross_category_pollution_rate'])*100:.1f}% vs Pure Vector", delta_color="inverse")
    rk4.metric("上下文 Token 节省率", f"{eff['token_savings_rate']*100:.1f}%", delta=f"{eff['full_kb_prompt_tokens']} → {int(eff['rag_top4_hydrated_tokens'])} tok")

    fig_rag = go.Figure(
        data=[
            go.Bar(name="Recall@3 (%)", x=[r["config_name"] for r in rows], y=[r["recall_at_3"] * 100 for r in rows], marker_color="#2563EB"),
            go.Bar(name="MRR@5 (%)", x=[r["config_name"] for r in rows], y=[r["mrr_at_5"] * 100 for r in rows], marker_color="#0D9488"),
            go.Bar(name="跨类目污染率 (%)", x=[r["config_name"] for r in rows], y=[r["cross_category_pollution_rate"] * 100 for r in rows], marker_color="#EA580C"),
        ]
    )
    fig_rag.update_layout(barmode="group", yaxis_title="百分比 (%)", yaxis_range=[0, 110], title="RAG 五组消融实验对比（越高越好，橙色污染率越低越好）")
    st.plotly_chart(fig_rag, use_container_width=True)
else:
    st.info("点击上方按钮即可运行 40 条 RAG 专项消融评测并生成图表。")

st.divider()
st.subheader("🧭 前置三级意图路由器专项评测（9 类意图 / 36 条分诊用例）")
if st.button("🧭 运行 36 条意图路由专项评测 (Intent Accuracy / 红线零逃逸 / 工具隔离)", use_container_width=True):
    with st.spinner("正在执行前置三级漏斗路由评测..."):
        api_post("/api/eval/router/run")
    st.success("路由专项评测完成！")
    st.rerun()

rt_latest = api_get("/api/eval/router/latest")
if rt_latest.get("available"):
    rt = rt_latest["report"]
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("9类意图分类准确率", f"{rt['overall_intent_accuracy']*100:.1f}%", delta=f"{rt['total_cases']} 条用例")
    t2.metric("安全/法务红线逃逸率", f"{rt['redline_escape_rate']*100:.1f}%", delta="严格要求 0.0%", delta_color="inverse")
    t3.metric("低置信/缺单号拒识率", f"{rt['low_confidence_rejection_rate']*100:.1f}%")
    t4.metric("最小权限工具隔离率", f"{rt['least_privilege_tool_isolation_rate']*100:.1f}%", delta=f"均耗时 {rt['avg_routing_latency_ms']} ms")
else:
    st.info("点击上方按钮即可运行 36 条意图路由专项评测。")

with st.expander("📄 查看完整评测原始 JSON 报告"):
    st.json(report)
