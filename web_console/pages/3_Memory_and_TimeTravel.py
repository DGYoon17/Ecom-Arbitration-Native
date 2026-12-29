from __future__ import annotations

import streamlit as st

from web_console.api_client import api_get, api_post

st.set_page_config(page_title="窗口 3 · 记忆治理与事件回放台", page_icon="🧠", layout="wide")
st.title("🧠 窗口 3 · 三层记忆治理 & Event Sourcing 倒带回放台")

tab_prec, tab_entity, tab_replay = st.tabs(
    ["📜 判例记忆审核 & 政策升版失效", "🛡️ 跨单实体风控档案 & 申诉洗白", "⏪ Event Sourcing 事件倒带回放"]
)

# ---- Tab 1: Precedent Memory Governance ----
with tab_prec:
    c_left, c_right = st.columns([2.2, 1])
    with c_right:
        st.markdown("#### 🔄 模拟平台政策版本升级（支持按具体条款粒度精准失效）")
        up_cat = st.selectbox("升级类目", ["apparel", "fresh", "electronics", "cosmetics", "general"])
        up_ver = st.text_input("新政策版本号", value=f"{up_cat}_v2.0")
        up_clauses_raw = st.text_input(
            "受影响条款 ID（可选，逗号分隔，留空则整类目失效）",
            value="",
            placeholder="例如: APP-1.3, APP-2.1",
        )
        if st.button("⚡ 升级政策并将旧版受影响判例标 STALE", use_container_width=True):
            cids = [c.strip() for c in up_clauses_raw.split(",") if c.strip()] or None
            res = api_post(
                "/api/policies/upgrade",
                {"category": up_cat, "new_version": up_ver, "affected_clause_ids": cids},
            )
            st.warning(
                f"政策 `{up_cat}` 已升至 `{up_ver}`：更新条款 `{res['updated_policy_chunks']}` 条，"
                f"自动将 `{res['marked_stale_precedents']}` 条受影响判例标为 `STALE` 失效！"
            )
            st.rerun()

    with c_left:
        st.markdown("#### 📜 判例程序性记忆库（CANDIDATE / CONFLICT_REVIEW → ACTIVE → STALE / SUSPENDED）")
        skills = api_get("/api/memory/precedents")["precedents"]
        if not skills:
            st.info("暂无判例技能。请在【窗口 2】对 `ORD-5001` 勾选「推翻 Agent 建议并填写纠偏理由」即可自动蒸馏新判例！")
        for sk in skills:
            badge = {
                "CANDIDATE": "🟡 CANDIDATE (待审核)",
                "ACTIVE": "🟢 ACTIVE (生效中)",
                "STALE": "⚪ STALE (政策升版已失效)",
                "REJECTED": "🔴 REJECTED",
                "CONFLICT_REVIEW": "🟠 CONFLICT_REVIEW (与已有判例冲突待裁定)",
                "SUSPENDED": "⛔ SUSPENDED (推翻率过高自动熔断)",
            }.get(sk["status"], sk["status"])
            with st.container(border=True):
                st.markdown(
                    f"**`{sk['skill_id']}`** | {badge} | 类目: `{sk['category']}` | "
                    f"政策版本: `{sk['source_policy_ver']}` | 支持数: `{sk.get('support_count', 1)}` | "
                    f"命中/采纳/推翻: `{sk.get('hit_count', 0)}/{sk.get('accepted_count', 0)}/{sk.get('overridden_count', 0)}`"
                )
                if sk.get("source_clause_ids"):
                    st.caption(f"依赖条款粒度锚点: `{', '.join(sk['source_clause_ids'])}`")
                if sk.get("conflict_with_skill_id"):
                    st.warning(f"⚠️ 与既有判例 `{sk['conflict_with_skill_id']}` 存在动作冲突，需人工复核。")
                st.write(f"- **触发场景**：{sk['trigger_condition']}")
                st.write(f"- **判责指导**：{sk['ruling_guideline']}")
                if sk["status"] == "CANDIDATE":
                    b0, b1, b2, _ = st.columns([1.4, 1.1, 1, 1.5])
                    if b0.button("🧪 Shadow 灰度回归评估", key=f"sh_{sk['skill_id']}"):
                        with st.spinner("正在隔离沙箱中对黄金回归集执行 Shadow Dry-Run..."):
                            sh_res = api_post(f"/api/memory/precedents/{sk['skill_id']}/shadow-eval")
                        st.session_state[f"shadow_{sk['skill_id']}"] = sh_res
                    if b1.button("✅ 审核激活 (ACTIVE)", key=f"act_{sk['skill_id']}", type="primary"):
                        api_post(f"/api/memory/precedents/{sk['skill_id']}/activate")
                        st.rerun()
                    if b2.button("❌ 驳回 (REJECTED)", key=f"rej_{sk['skill_id']}"):
                        api_post(f"/api/memory/precedents/{sk['skill_id']}/reject")
                        st.rerun()
                    if st.session_state.get(f"shadow_{sk['skill_id']}"):
                        sh = st.session_state[f"shadow_{sk['skill_id']}"]
                        if sh["gate_passed"]:
                            st.success(
                                f"✅ Shadow 灰度回归通过！命中目标灰区用例 `{sh['target_cases_improved']}` 条，"
                                f"对其他风控/低危护栏用例零误伤（回归退化=`{sh['collateral_regressions']}`）"
                            )
                        else:
                            st.error(f"❌ Shadow 回归发现 `{sh['collateral_regressions']}` 处误伤，建议驳回该判例！")
                        st.json(sh["details"])

# ---- Tab 2: Entity Risk Memory ----
with tab_entity:
    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.markdown("#### 🛡️ 跨单实体风控记忆（版本链 `supersedes_id` + 逐事件衰减 + 商家追责 + 2-Hop 超级节点剪枝）")
    with h_col2:
        if st.button("🧹 执行记忆生命周期 GC", use_container_width=True):
            gc_res = api_post("/api/memory/gc")
            st.info(
                f"GC 完成：归档过期记忆 `{gc_res['entity_memory_gc']['archived_count']}` 条，"
                f"清理过期会话 `{gc_res['expired_sessions_deleted']}` 条，"
                f"清理溢写文件 `{gc_res['expired_spill_files_deleted']}` 个。"
            )
    mems = api_get("/api/memory/entities")["memories"]
    if not mems:
        st.info("暂无实体风控记忆。")
    for m in mems:
        status_txt = "🟢 生效中" if m["is_active"] else ("📦 已归档" if m.get("archived") else f"⚪ 已软失效 ({m.get('invalidation_note')})")
        with st.container(border=True):
            col_m1, col_m2 = st.columns([3, 1])
            with col_m1:
                sup = f" | 覆盖前版: `{m['supersedes_id']}`" if m.get("supersedes_id") else ""
                st.markdown(
                    f"**`{m['memory_id']}`** | `{m['entity_type']}:{m['entity_id']}` | 标签: **`{m['risk_tag']}`** | {status_txt}{sup}"
                )
                st.write(
                    f"累计次数: `{m['occurrence_count']}` | 初始权重: `{m['salience']}` | "
                    f"衰减系数 λ: `{m['decay_lambda']}` | **当前有效风险分**: `{m['effective_risk_score']}`"
                )
                st.caption(m["fact_summary"])
            with col_m2:
                if m["is_active"]:
                    reason = st.text_input("洗白理由", value="人工复核确认为误判，申诉洗白", key=f"rsn_{m['memory_id']}")
                    if st.button("🧹 软失效洗白 (INVALIDATE)", key=f"inv_{m['memory_id']}"):
                        api_post(f"/api/memory/entities/{m['memory_id']}/invalidate", {"reason": reason})
                        st.rerun()

# ---- Tab 3: Event Sourcing Time-Travel Replay ----
with tab_replay:
    st.markdown("#### ⏪ 无框架 Event Sourcing 时间轴倒带回放（Time-Travel Debugger）")
    disputes = api_get("/api/disputes")["disputes"]
    if not disputes:
        st.info("暂无工单记录，请先在【窗口 1】发起任意纠纷。")
    else:
        did = st.selectbox("选择要回放的工单", [d["dispute_id"] for d in disputes])
        detail = api_get(f"/api/disputes/{did}")
        events = detail["events"]
        max_seq = max(e["seq_no"] for e in events)
        seq = st.slider("拖动事件序号滑块回放历史快照 (seq_no)", min_value=0, max_value=max_seq, value=max_seq) if max_seq > 0 else 0

        replay = api_get(f"/api/disputes/{did}/replay", params={"seq_no": seq})
        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            st.markdown("**不可变事件流水表 (`workflow_events`)**")
            for e in events:
                marker = "👉 " if e["seq_no"] == seq else ""
                st.markdown(
                    f"{marker}`seq={e['seq_no']}` | `{e['from_status']} → {e['to_status']}` | "
                    f"**{e['event_type']}** (`{e['actor']}`)"
                )
        with c2:
            st.markdown(f"**重建后的历史状态快照 (`seq_no = {seq}`, 状态 = `{replay['status_at_seq']}`)**")
            st.json(replay["reconstructed_state"])
