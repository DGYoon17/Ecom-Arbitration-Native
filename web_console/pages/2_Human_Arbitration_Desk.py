from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

from web_console.api_client import api_get, api_post

st.set_page_config(page_title="窗口 2 · 人工仲裁小二 HITL 审批台", page_icon="⚖️", layout="wide")
st.title("⚖️ 窗口 2 · 人工仲裁小二 HITL 审批台")

hitl_list = api_get("/api/disputes", params={"status": "WAITING_HITL"})["disputes"]
if not hitl_list:
    st.success("🎉 当前无待审 L3 人工仲裁工单！请先在【窗口 1】提交剧本 4 / 5 / 6A / 7 生成高危或大额案件。")
    st.stop()

selected_did = st.sidebar.radio(
    f"📌 待审队列 ({len(hitl_list)})",
    [d["dispute_id"] for d in hitl_list],
    format_func=lambda did: next(
        f"{d['dispute_id']} | {d['order_id']} (v{d['version']})" for d in hitl_list if d["dispute_id"] == did
    ),
)

detail = api_get(f"/api/disputes/{selected_did}")
inst = detail["instance"]
state = inst["state_json"]
order_snap = state["order_snapshot"]
logistics = state["logistics_summary"]
rg = state["risk_gate"]
ruling = state["proposed_ruling"]
visual_facts = state.get("visual_facts") or []
dry_run = state.get("dry_run_preview") or {}

# Top alert bar
if rg.get("hard_flags"):
    st.error(f"🚨 确定性风控硬拦截命中：{'  |  '.join(rg['hard_flags'])}")
else:
    st.info(f"ℹ️ 转人工原因：{rg.get('routing_reason')}")

col1, col2, col3 = st.columns([1.2, 1.2, 1.3])

# Column 1: Multimodal Visual Evidence & Side-by-Side Fraud Dedup Comparison
with col1:
    st.subheader("1️⃣ 多模态视觉取证 & 盗图比对")
    st.markdown(f"**买家申诉**：{state['buyer_claim']}")
    st.markdown(f"**商家抗辩**：{state.get('merchant_defense') or '无'}")
    for vf in visual_facts:
        st.markdown(f"- 图片 `{vf['image_id']}` | 识别瑕疵：`{vf['defect_type']}` | 面单OCR：`{vf['ocr_waybill_no']}` (核验一致: `{vf['waybill_matches_order']}`)")
        st.caption(vf["evidence_desc"])
        if vf.get("duplicate_fraud_hit"):
            st.error(
                f"🔍 跨单盗图实锤！匹配历史单 `{vf['duplicate_source_order']}` "
                f"(pHash汉明距离=`{vf['duplicate_hamming']}`, 视觉余弦=`{vf['duplicate_cosine']}`)"
            )
            ic1, ic2 = st.columns(2)
            if vf.get("file_path") and Path(vf["file_path"]).exists():
                ic1.image(vf["file_path"], caption="当前买家上传图", use_container_width=True)
            if vf.get("duplicate_source_path") and Path(vf["duplicate_source_path"]).exists():
                ic2.image(vf["duplicate_source_path"], caption=f"历史原图({vf['duplicate_source_order']})", use_container_width=True)
        elif vf.get("file_path") and Path(vf["file_path"]).exists():
            st.image(vf["file_path"], caption=vf["image_id"], width=300)

# Column 2: Objective System Ground Truth (Weights, IM Promises, Entity Risk Memory)
with col2:
    st.subheader("2️⃣ 客观底座核验（不可篡改）")
    st.write(
        f"**订单** `{order_snap['order_id']}` | 类目：`{order_snap['category']}` | "
        f"实付：`¥{order_snap['paid_amount']}` | 运费险：`{order_snap['has_return_insur']}`"
    )
    ship_w = logistics.get("ship_weight_g")
    ret_w = logistics.get("return_weight_g")
    if ship_w and ret_w is not None:
        fig = go.Figure(
            data=[
                go.Bar(
                    x=["商家发货称重 (g)", "买家退回称重 (g)"],
                    y=[ship_w, ret_w],
                    marker_color=["#2563EB", "#DC2626" if (logistics.get("weight_diff_ratio") or 0) > 0.35 else "#16A34A"],
                    text=[f"{ship_w}g", f"{ret_w}g"],
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(height=230, margin=dict(l=10, r=10, t=25, b=10), title=f"物流称重核验（偏差 {int((logistics.get('weight_diff_ratio') or 0)*100)}%）")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption(f"物流发货称重：{ship_w}g（暂无退回称重记录）")

    st.markdown("**站内 IM 商家承诺核查**")
    if state.get("im_promises"):
        for p in state["im_promises"]:
            st.success(f"💬 命中商家承诺：{p}")
    else:
        st.caption("未检测到特殊运费/赔付口头承诺")

    st.markdown("**跨单实体风控记忆**")
    mems = (state.get("entity_risk_profile") or {}).get("memories") or []
    if mems:
        for m in mems:
            st.warning(f"[{m['entity_type']}] `{m['risk_tag']}` (次数:{m['occurrence_count']}, 有效风险分:{m['effective_risk_score']}) — {m['fact_summary']}")
    else:
        st.caption("该买家/地址/商家暂无不良风控记忆")

# Column 3: Agent Proposal + Policies/Precedents + Dry-Run + Human Signing Form
with col3:
    st.subheader("3️⃣ Agent 建议 & 签核执行")
    st.info(
        f"**建议动作**：`{ruling['recommended_action']}`\n\n"
        f"**建议退款**：`¥{ruling['refund_amount']}` | **运费承担**：`{ruling['shipping_payer']}`\n\n"
        f"**判责理由**：{ruling['reasoning_summary']}"
    )
    with st.expander(f"📚 引用平台规则条款 ({len(ruling.get('cited_policy_ids', []))}) & 判例记忆 ({len(ruling.get('cited_precedent_ids', []))})"):
        for p in state.get("matched_policies", []):
            scores = (
                f"BM25=`{p.get('bm25_score', '-')}` | Vec=`{p.get('vector_score', '-')}` | "
                f"Rerank=`{p.get('rerank_score', '-')}`"
            )
            st.markdown(f"- **`{p['clause_id']}`** (`{p.get('doc_type', 'policy')}` · {p['policy_version']}) **{p['title']}**  \n  {scores}")
            if p.get("parent_context"):
                st.caption(f"↳ 父章节前提 [{p.get('parent_title', '')}]：{p['parent_context']}")
            st.write(p["content"])
        for pr in state.get("matched_precedents", []):
            st.success(f"- **判例 `{pr['skill_id']}`** ({pr['source_policy_ver']})：{pr['ruling_guideline']}")

    with st.expander("💰 settlement-mcp Dry-Run 资金预演 Diff", expanded=True):
        st.json(dry_run)

    st.divider()
    with st.form("human_ruling_form"):
        st.markdown("#### ✍️ 人工仲裁终审（将自动签发 HMAC-SHA256 授权 Token）")
        approver_id = st.text_input("审批小二工号", value="SPECIALIST_007")
        action_opts = ["REJECT_CLAIM", "RETURN_REFUND", "PARTIAL_REFUND", "FULL_REFUND"]
        rec_act = ruling["recommended_action"] if ruling["recommended_action"] in action_opts else "RETURN_REFUND"
        final_action = st.selectbox("终审动作", action_opts, index=action_opts.index(rec_act))
        final_amount = st.text_input(
            "终审退款金额 (¥，REJECT_CLAIM 请填 0.00)",
            value="0.00" if final_action == "REJECT_CLAIM" else ruling["refund_amount"],
        )
        ship_opts = ["NONE", "INSURANCE", "MERCHANT", "BUYER"]
        rec_ship = ruling.get("shipping_payer", "NONE")
        shipping_payer = st.selectbox("运费承担方", ship_opts, index=ship_opts.index(rec_ship) if rec_ship in ship_opts else 0)
        overridden = st.checkbox(
            "推翻 Agent 建议（勾选并填写理由将触发后台异步蒸馏新判例记忆！）",
            value=("ORD-5001" == order_snap["order_id"]),
        )
        override_reason = st.text_area(
            "纠偏理由（用于沉淀为 CANDIDATE 判例记忆）",
            value="外鞋盒运输轻度压损不影响穿着且鞋体全新，严禁仅退款；支持退货退款且由运费险兜底承担运费。"
            if order_snap["order_id"] == "ORD-5001"
            else "",
        )
        submitted = st.form_submit_button("✅ 提交终审裁决并执行幂等结算", type="primary", use_container_width=True)

    if submitted:
        res = api_post(
            f"/api/disputes/{selected_did}/human-ruling",
            {
                "approver_id": approver_id,
                "approved": final_action != "REJECT_CLAIM",
                "overridden": overridden,
                "final_action": final_action,
                "final_refund_amount": "0.00" if final_action == "REJECT_CLAIM" else final_amount,
                "shipping_payer": shipping_payer,
                "override_reason": override_reason,
            },
        )
        st.success(f"终审已完成！工单状态：`{res['status']}` (v{res['version']})")
        if overridden and override_reason:
            st.info("🧠 已触发异步反思 Worker 蒸馏候选判例！请前往【窗口 3 · Memory & Time-Travel】审核激活该判例。")
        st.rerun()
