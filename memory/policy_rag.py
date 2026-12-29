from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import yaml

from engine.config import settings
from engine.model_router import model_router, tokenize_chinese
from infra.db import ArbitrationRepository

# Colloquial buyer complaint -> formal e-commerce arbitration vocabulary bridge
_COLLOQUIAL_EXPANSIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"烂果|坏果|发霉|压烂|流汁|腐烂"), "生鲜 坏果包赔 腐烂比例 签收24小时 仅退款"),
    (re.compile(r"化冻|冰袋化|融化|腥臭|冷链"), "冷链 冷冻食品 化冻 冰袋失效 变质"),
    (re.compile(r"大闸蟹|活虾|死了|死蟹|吐水"), "鲜活水产 死亡赔付 蟹脐 吐水失重"),
    (re.compile(r"冰衣|化水|缩水|净重|缺斤少两"), "冻品 解冻失水率 包冰净重 短斤缺两"),
    (re.compile(r"果径|个头小|不甜|偏酸|糖度"), "水果 果径规格 甜度 主观口感 测糖"),
    (re.compile(r"溢胶|开胶|脱胶|断底"), "鞋靴 溢胶 开胶 轻微瑕疵 局部补偿 质量问题"),
    (re.compile(r"鞋盒|外箱|纸箱压扁|压痕"), "外鞋盒 外包装 压损 鞋体完好 仅退款"),
    (re.compile(r"防盗扣|防调包扣|吊牌|剪了|剪掉"), "防盗扣 吊牌 剪除 二次销售 七天无理由"),
    (re.compile(r"内裤|袜子|泳衣|贴身|洗缩水|起球|钻绒"), "贴身衣物 卫生例外 洗涤缩水 羽绒服钻绒"),
    (re.compile(r"包运费|免运费|客服答应|聊天承诺"), "站内承诺 站内 IM 聊天记录 退货运费 商家承担"),
    (re.compile(r"空包|调包|称重|变轻|砖头|克重"), "空包 调包 称重偏差 35% 冻结 黄金克重"),
    (re.compile(r"激活|拆封|塑封|SN码|IMEI|ID锁|查找锁"), "3C数码 拆封 联网激活 SN码 云账号 查找锁"),
    (re.compile(r"坏点|亮点|暗点|漏光|后封|翻新|进液"), "屏幕坏点 国家三包 后封机 翻新 进液受潮"),
    (re.compile(r"过敏|红肿|烂脸|起疹|临期|没中文标签"), "皮肤过敏 二级医院 诊断证明 临期美妆 跨境无中文标签"),
    (re.compile(r"打孔|安装|装好了|拆机费|进不去电梯|气源"), "大家电 打孔安装 拆机费 尺寸 鉴定单 气源"),
    (re.compile(r"金价跌|金条|黄金|翡翠|棉絮|国检|培育钻"), "投资金条 金价波动 克重偏差 国检复检 防调包扣 翡翠"),
    (re.compile(r"奶粉|瘪罐|爆罐|胀袋|过期|虫子|塑料|异物|十倍"), "婴幼儿奶粉 瘪罐 胀袋 食品安全法 148条 十倍赔偿"),
    (re.compile(r"刻字|定制|改裤脚|卡密|充错|定金|尾款|课程"), "私人定制 确认稿 虚拟卡密 预售定金 线上课程"),
    (re.compile(r"满减|满300|凑单|赠品|小样|价保|降价|运费险|保税仓|关税"), "跨店满减 分摊实付 赠品扣款 价保排除 运费险 跨境保税 税费"),
    (re.compile(r"驿站|快递柜|没取|拒收|到付|开箱视频|红章|微信截图"), "代收点 驿站 拒收 到付件 一镜到底开箱视频 快递红章 微信截图"),
    (re.compile(r"盗图|网图|假图|P图|AI修图|马甲|换号"), "跨单盗图 pHash AIGC修图 2跳团伙 恶意滥用"),
]


def parse_hierarchical_markdown(md_path: Path) -> list[dict[str, Any]]:
    """
    Parse YAML frontmatter + Parent-Child hierarchical Markdown into structured chunks:
    - Frontmatter: category, doc_type, policy_version, title
    - Parent section: '# [PARENT_ID] Parent Title' + optional '> 适用前提与例外说明：...'
    - Child clause:   '## [CLAUSE_ID] Clause Title' + body text
    Also gracefully supports legacy '# CLAUSE_ID | Title' flat markdown files.
    """
    raw = md_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw
    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    if fm_match:
        meta = yaml.safe_load(fm_match.group(1)) or {}
        body = fm_match.group(2)

    category = str(meta.get("category", "general"))
    doc_type = str(meta.get("doc_type", "policy"))
    policy_version = str(meta.get("policy_version", f"{category}_v1.0"))
    source_file = md_path.name

    chunks: list[dict[str, Any]] = []
    # Check hierarchical '# [PARENT]' + '## [CHILD]' format
    if re.search(r"(?m)^##\s+\[", body):
        parent_sections = re.split(r"(?m)^#\s+", body)
        for psec in parent_sections:
            psec = psec.strip()
            if not psec:
                continue
            lines = psec.splitlines()
            p_header = lines[0].strip()
            pm = re.match(r"^\[([^\]]+)\]\s*(.+)$", p_header)
            parent_id = pm.group(1).strip() if pm else f"{category.upper()}-P"
            parent_title = pm.group(2).strip() if pm else p_header

            # Extract parent precondition blockquotes before first '## '
            rest = "\n".join(lines[1:])
            first_child_pos = re.search(r"(?m)^##\s+", rest)
            parent_intro = rest[: first_child_pos.start()] if first_child_pos else rest
            parent_context = "\n".join(
                ln.lstrip(">").strip() for ln in parent_intro.splitlines() if ln.strip().startswith(">")
            ).strip()

            if not first_child_pos:
                continue
            child_part = rest[first_child_pos.start() :]
            child_sections = re.split(r"(?m)^##\s+", child_part)
            for csec in child_sections:
                csec = csec.strip()
                if not csec:
                    continue
                clines = csec.splitlines()
                c_header = clines[0].strip()
                cm = re.match(r"^\[([^\]]+)\]\s*(.+)$", c_header)
                clause_id = cm.group(1).strip() if cm else f"{category.upper()}-{len(chunks)+1}"
                clause_title = cm.group(2).strip() if cm else c_header
                clause_body = "\n".join(clines[1:]).strip()
                chunks.append(
                    {
                        "clause_id": clause_id,
                        "category": category,
                        "doc_type": doc_type,
                        "policy_version": policy_version,
                        "parent_id": parent_id,
                        "parent_title": parent_title,
                        "parent_context": parent_context,
                        "source_file": source_file,
                        "title": clause_title,
                        "content": clause_body,
                    }
                )
        return chunks

    # Fallback: legacy flat '# CLAUSE_ID | Title' markdown
    sections = re.split(r"(?m)^#\s+", body)
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        header = lines[0].strip()
        cbody = "\n".join(lines[1:]).strip()
        if "|" in header:
            clause_id, title = [part.strip() for part in header.split("|", 1)]
        else:
            clause_id = f"{category.upper()}-{len(chunks) + 1}"
            title = header
        chunks.append(
            {
                "clause_id": clause_id,
                "category": category,
                "doc_type": doc_type,
                "policy_version": policy_version,
                "parent_id": "",
                "parent_title": "",
                "parent_context": "",
                "source_file": source_file,
                "title": title,
                "content": cbody,
            }
        )
    return chunks


async def ingest_knowledge_base(repo: ArbitrationRepository, kb_dir: Path) -> dict[str, Any]:
    """
    Auto-discover and ingest ALL hierarchical Markdown files under kb_dir/**/*.md.
    Computes jieba search tokens + vector embeddings for every child clause while retaining Parent context.
    """
    md_files = sorted(kb_dir.rglob("*.md"))
    total_chunks = 0
    files_ingested: list[str] = []

    for md_path in md_files:
        parsed = parse_hierarchical_markdown(md_path)
        if not parsed:
            continue
        files_ingested.append(md_path.name)
        for item in parsed:
            indexable_text = f"{item['clause_id']} {item['parent_title']} {item['title']} {item['content']}"
            item["tokenized_content"] = tokenize_chinese(indexable_text)
            item["embedding"] = await model_router.embed_text(indexable_text)
            item["is_active"] = True
            await repo.upsert_policy_chunk(item)
            total_chunks += 1

    return {"files_ingested": len(files_ingested), "total_chunks": total_chunks}


async def ingest_policy_directory(repo: ArbitrationRepository, policies_dir: Path) -> int:
    """Backward-compatible wrapper: ingests hierarchical knowledge_base/ if present, else policies_dir."""
    kb_sibling = policies_dir.parent / "knowledge_base"
    target = kb_sibling if kb_sibling.exists() else policies_dir
    res = await ingest_knowledge_base(repo, target)
    return int(res["total_chunks"])


async def rewrite_query_for_rag(raw_query: str, category: str | None = None) -> str:
    """
    Stage 1 — Query Rewriting / Expansion:
    Bridges colloquial buyer complaints to formal platform policy terminology.
    Uses deterministic domain synonym expansion + optional FAST LLM rewriting when live API is enabled.
    """
    expansions: list[str] = []
    for pat, formal_terms in _COLLOQUIAL_EXPANSIONS:
        if pat.search(raw_query):
            expansions.append(formal_terms)

    if not settings.mock_llm and settings.llm_api_key and settings.llm_api_key != "your-api-key-here":
        try:
            resp = await model_router.chat_complete(
                task_tier="FAST",
                messages=[
                    {
                        "role": "system",
                        "content": "将买家/商家口语化电商售后描述改写为精简的书面规则检索关键词（不超过40字，仅输出关键词）。",
                    },
                    {"role": "user", "content": f"类目:{category or '通用'}\n原文:{raw_query[:300]}"},
                ],
                temperature=0.0,
            )
            llm_kw = (resp.choices[0].message.content or "").strip()
            if llm_kw:
                expansions.append(llm_kw)
        except Exception:
            pass

    if not expansions:
        return raw_query
    return f"{raw_query} {' '.join(expansions)}"


async def _call_external_reranker(query: str, docs: list[str]) -> list[float] | None:
    if not settings.rerank_api_url or not settings.rerank_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                settings.rerank_api_url,
                headers={"Authorization": f"Bearer {settings.rerank_api_key}"},
                json={"model": settings.rerank_model, "query": query, "documents": docs},
            )
            resp.raise_for_status()
            data = resp.json()
            scores = [0.0] * len(docs)
            for item in data.get("results", []):
                idx = int(item["index"])
                if 0 <= idx < len(scores):
                    scores[idx] = float(item.get("relevance_score", 0.0))
            return scores
    except Exception:
        return None


async def rerank_candidates(
    raw_query: str,
    expanded_query: str,
    category: str | None,
    candidates: list[dict[str, Any]],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """
    Stage 3 — Cross-Encoder / Feature Reranker:
    Calls configured external Cross-Encoder Rerank API if enabled; otherwise applies a high-precision
    local cross-feature scorer (title coverage + body coverage + bigram match + exact category boost + RRF prior).
    """
    if not candidates:
        return []

    ext_scores = await _call_external_reranker(
        expanded_query,
        [f"{c['title']} {c['content']}" for c in candidates],
    )
    if ext_scores is not None:
        ranked = sorted(zip(ext_scores, candidates), key=lambda x: x[0], reverse=True)
        out = []
        for sc, item in ranked[:top_k]:
            copy = dict(item)
            copy["rerank_score"] = round(sc, 4)
            out.append(copy)
        return out

    q_tokens = set(tokenize_chinese(expanded_query).split())
    raw_tokens = set(tokenize_chinese(raw_query).split())
    max_rrf = max((float(c.get("rrf_score", 0.0)) for c in candidates), default=1.0) or 1.0

    scored: list[tuple[float, dict[str, Any]]] = []
    for c in candidates:
        title_toks = set(tokenize_chinese(f"{c['clause_id']} {c['title']} {c.get('parent_title', '')}").split())
        body_toks = set(tokenize_chinese(c["content"]).split())

        title_cov = len(q_tokens & title_toks) / max(len(q_tokens), 1)
        raw_title_cov = len(raw_tokens & title_toks) / max(len(raw_tokens), 1)
        body_cov = len(q_tokens & body_toks) / max(len(q_tokens), 1)
        rrf_norm = float(c.get("rrf_score", 0.0)) / max_rrf

        # Category & doc-type prioritization: exact category policy > general policy/sop > case_study
        cat_bonus = 0.16 if (category and c["category"] == category) else 0.0
        doc_bonus = 0.06 if c.get("doc_type") == "policy" else (0.03 if c.get("doc_type") == "sop" else 0.0)

        final_score = (
            0.34 * rrf_norm
            + 0.28 * title_cov
            + 0.18 * raw_title_cov
            + 0.20 * body_cov
            + cat_bonus
            + doc_bonus
        )
        copy = dict(c)
        copy["lexical_coverage"] = round(max(title_cov, body_cov), 4)
        copy["rerank_score"] = round(final_score, 4)
        scored.append((final_score, copy))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


async def retrieve_policies_hybrid(
    repo: ArbitrationRepository,
    category: str | None,
    query: str,
    top_k: int = 4,
    *,
    use_query_rewrite: bool = True,
    use_rerank: bool = True,
    retrieval_mode: str = "hybrid",
) -> list[dict[str, Any]]:
    """
    4-Stage Industrial RAG Pipeline:
    1. Query Rewriting / Colloquial-to-Policy Expansion
    2. Metadata Pre-Filter + Coarse Recall (BM25 + pgvector RRF, Top-15)
    3. Cross-Encoder / Cross-Feature Reranking (Top-15 -> Top-K)
    4. Parent-Child Hydration (Small-to-Big: attaches parent preconditions & exemptions)
    """
    effective_query = await rewrite_query_for_rag(query, category) if use_query_rewrite else query
    tokenized = tokenize_chinese(effective_query)
    emb = await model_router.embed_text(effective_query)

    coarse_k = max(top_k * 4, 15) if use_rerank else top_k
    candidates = await repo.search_policies_hybrid(
        category=category,
        tokenized_query=tokenized,
        query_embedding=emb,
        top_k=coarse_k,
        retrieval_mode=retrieval_mode,
    )

    if use_rerank:
        final_hits = await rerank_candidates(query, effective_query, category, candidates, top_k=top_k)
    else:
        final_hits = candidates[:top_k]

    # Stage 4: Parent-Child context hydration (Small-to-Big)
    for hit in final_hits:
        p_ctx = hit.get("parent_context", "")
        p_title = hit.get("parent_title", "")
        if p_ctx:
            hit["hydrated_context"] = f"[{p_title}] {p_ctx}\n【条款 {hit['clause_id']} · {hit['title']}】{hit['content']}"
        else:
            hit["hydrated_context"] = f"【条款 {hit['clause_id']} · {hit['title']}】{hit['content']}"
    return final_hits
