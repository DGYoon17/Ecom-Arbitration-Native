from __future__ import annotations

import streamlit as st

from web_console.api_client import API_BASE_URL, api_get, api_post

st.set_page_config(
    page_title="电商售后智能仲裁中台 (Strategy 2 Full-Native)",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ 企业级多模态电商售后仲裁 Agent 控制台")
st.caption("策略 2 全原生架构：自研 Durable FSM 乐观锁状态机 · Event Sourcing 回放 · 读写隔离 MCP · 三层记忆自进化")

try:
    health = api_get("/health")
except Exception as exc:
    st.error(f"无法连接后端 FastAPI 服务（`{API_BASE_URL}`）：{exc}")
    st.info("请先启动后端：`uvicorn api.main:app --port 8000`")
    st.stop()

counts = health["counts"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("仿真订单数", counts["orders"])
c2.metric("人工待审 (L3 HITL)", counts["waiting_hitl"])
c3.metric("等待补证/协商 (L2)", counts["waiting_evidence"])
c4.metric("已激活判例记忆", counts["precedents_active"], delta=f"待审 {counts['precedents_candidate']}")
c5.metric("跨单风控记忆", counts["entity_risk_memories"])

st.divider()
col_a, col_b = st.columns([2, 1])
with col_a:
    st.subheader("🧭 4 合 1 交互工作台导航（请点击左侧边栏切换）")
    st.markdown(
        """
        1. **窗口 1 · Dispute Simulator（纠纷进件与补证模拟）**：一键加载 7 大典型电商售后剧本（L1 自动退、L2 协商/补证、盗图+Prompt注入、空包称重异常、跨号薅羊毛、鞋盒灰区进化），实时上传图片与模拟买家补证。
        2. **窗口 2 · Human Arbitration Desk（人工小二 HITL 审批台）**：双边证据并排质证、**盗图原图对比**、**物流收发称重柱状图**、IM 商家承诺高亮、`Dry-Run` 资金预演、签发 HMAC Token 执行结算或**推翻纠偏触发判例蒸馏**。
        3. **窗口 3 · Memory & Time-Travel（记忆治理与事件回放台）**：审核 `CANDIDATE` 判例上线、一键模拟政策升版触发 `STALE` 失效、实体风控申诉洗白、以及**Event Sourcing 时间轴倒带回放**。
        4. **窗口 4 · Eval & Observability（评测报告与可观测看板）**：一键运行 64 条仿真对抗评测集、对比单模型 Baseline vs 本系统指标、查看**灰区判例学习曲线**与乐观锁并发压测结果。
        """
    )

with col_b:
    st.subheader("⚙️ 当前运行配置")
    st.json(
        {
            "storage_backend": health["storage_backend"],
            "queue_backend": health["queue_backend"],
            "mcp_transport_mode": health["mcp_transport_mode"],
            "mock_llm": health["mock_llm"],
            "max_auto_refund_amount": f"¥{health['max_auto_refund_amount']}",
            "api_base_url": API_BASE_URL,
        }
    )
    if st.button("🔄 重置/刷新仿真业务底座数据", use_container_width=True):
        res = api_post("/api/seed")
        st.success(f"数据初始化完成：{res['summary']}")
        st.rerun()
