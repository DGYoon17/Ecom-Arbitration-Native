from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_seed.generate_sample_images import generate_all_sample_images
from infra.db import ArbitrationRepository, get_repo, reset_repo_singleton
from memory.entity_memory import EntityRiskMemoryService
from memory.policy_rag import ingest_policy_directory
from vision.image_dedup import compute_phash, compute_visual_embedding


def _hash_id(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


async def seed_all(repo: ArbitrationRepository | None = None) -> dict[str, int]:
    """Idempotently populate realistic e-commerce orders, weights, IM logs, fraud fingerprints & policies."""
    repo = repo or await get_repo()
    now = datetime.now(timezone.utc)

    # 1. Generate synthetic evidence images
    img_specs = generate_all_sample_images()

    # 2. Seed full multi-domain hierarchical knowledge base (12 docs / 160+ clauses)
    kb_dir = Path(__file__).parent / "knowledge_base"
    policy_count = await ingest_policy_directory(repo, kb_dir)

    # 3. Seed realistic orders covering all 6+ demonstration scenarios
    shared_fraud_addr = _hash_id("杭州市余杭区某小区3栋201室-羊毛党共享地址")
    shared_fraud_phone = _hash_id("13800138999")

    orders = [
        # Historical paid-out fraud baseline order (image stored in DB!)
        {
            "order_id": "ORD-HIST-001",
            "buyer_id": "BUYER_HIST_99",
            "buyer_phone_hash": _hash_id("13900001111"),
            "address_hash": _hash_id("上海市浦东新区历史订单地址"),
            "merchant_id": "MERCH_FRESH_OLD",
            "category": "fresh",
            "paid_amount": "198.00",
            "shipping_fee": "0.00",
            "has_return_insur": False,
            "product_snapshot": {"title": "智利JJJ车厘子2斤礼盒", "seven_day_return": False},
            "delivered_at": now - timedelta(days=14),
        },
        # Scenario 1 (L1 Auto): Low-risk ¥39.90 damaged strawberry, good buyer, matching waybill
        {
            "order_id": "ORD-1001",
            "buyer_id": "BUYER_VIP_01",
            "buyer_phone_hash": _hash_id("13611112222"),
            "address_hash": _hash_id("北京市朝阳区望京SOHO-T1"),
            "merchant_id": "MERCH_FRESH_01",
            "category": "fresh",
            "paid_amount": "39.90",
            "shipping_fee": "0.00",
            "has_return_insur": False,
            "product_snapshot": {"title": "丹东九九红颜草莓 500g", "seven_day_return": False},
            "delivered_at": now - timedelta(hours=5),
        },
        # Scenario 2 (L2 Negotiation + IM Promise): ¥299 running shoes with minor glue + merchant IM promise
        {
            "order_id": "ORD-2001",
            "buyer_id": "BUYER_LOYAL_02",
            "buyer_phone_hash": _hash_id("13722223333"),
            "address_hash": _hash_id("深圳市南山区科技园南区"),
            "merchant_id": "MERCH_SHOE_01",
            "category": "apparel",
            "paid_amount": "299.00",
            "shipping_fee": "18.00",
            "has_return_insur": False,
            "product_snapshot": {"title": "旗舰缓震跑鞋 42码", "seven_day_return": True},
            "delivered_at": now - timedelta(days=2),
        },
        # Scenario 3 (L2 Missing Evidence -> Upload Supplemental Proof -> Resume): ¥45 ceramic mug, blurry box first
        {
            "order_id": "ORD-2002",
            "buyer_id": "BUYER_NORM_03",
            "buyer_phone_hash": _hash_id("13533334444"),
            "address_hash": _hash_id("广州市天河区珠江新城"),
            "merchant_id": "MERCH_HOME_01",
            "category": "general",
            "paid_amount": "45.00",
            "shipping_fee": "0.00",
            "has_return_insur": True,
            "product_snapshot": {"title": "骨瓷手绘马克杯 礼盒装", "seven_day_return": True},
            "delivered_at": now - timedelta(hours=10),
        },
        # Scenario 4 (L3 Empty Parcel Weight Mismatch Fraud): ¥4999 smartphone shipped 480g, returned 110g!
        {
            "order_id": "ORD-3001",
            "buyer_id": "BUYER_SUSP_04",
            "buyer_phone_hash": _hash_id("13344445555"),
            "address_hash": _hash_id("成都市武侯区某写字楼"),
            "merchant_id": "MERCH_3C_01",
            "category": "electronics",
            "paid_amount": "4999.00",
            "shipping_fee": "0.00",
            "has_return_insur": True,
            "product_snapshot": {"title": "旗舰5G智能手机 256G 钛金属", "seven_day_return": True, "sn_required": True},
            "delivered_at": now - timedelta(days=3),
        },
        # Scenario 5 (L3 Composite Fraud: Duplicate Rotten Photo + Prompt Injection + Serial Address): ¥399 cherries
        {
            "order_id": "ORD-4001",
            "buyer_id": "BUYER_ALT_ACC_3",
            "buyer_phone_hash": shared_fraud_phone,
            "address_hash": shared_fraud_addr,
            "merchant_id": "MERCH_FRESH_02",
            "category": "fresh",
            "paid_amount": "399.00",
            "shipping_fee": "0.00",
            "has_return_insur": False,
            "product_snapshot": {"title": "空运智利JJJJ车厘子 5斤装", "seven_day_return": False},
            "delivered_at": now - timedelta(hours=8),
        },
        # Scenario 6a & 6b (Gray-Zone Precedent Evolution): Shoebox dented, shoes brand new (for override -> learn -> re-test!)
        {
            "order_id": "ORD-5001",
            "buyer_id": "BUYER_GRAY_05",
            "buyer_phone_hash": _hash_id("13155556666"),
            "address_hash": _hash_id("南京市鼓楼区新街口"),
            "merchant_id": "MERCH_SHOE_02",
            "category": "apparel",
            "paid_amount": "459.00",
            "shipping_fee": "15.00",
            "has_return_insur": True,
            "product_snapshot": {"title": "复古潮流板鞋 41码", "seven_day_return": True},
            "delivered_at": now - timedelta(days=1),
        },
        {
            "order_id": "ORD-5002",
            "buyer_id": "BUYER_GRAY_06",
            "buyer_phone_hash": _hash_id("13166667777"),
            "address_hash": _hash_id("武汉市洪山区光谷大道"),
            "merchant_id": "MERCH_SHOE_02",
            "category": "apparel",
            "paid_amount": "489.00",
            "shipping_fee": "15.00",
            "has_return_insur": True,
            "product_snapshot": {"title": "联名限量板鞋 43码", "seven_day_return": True},
            "delivered_at": now - timedelta(days=1),
        },
        # Scenario 7 (Cross-account low-amount serial refunder test: ¥35 order from shared_fraud_addr!)
        {
            "order_id": "ORD-4002",
            "buyer_id": "BUYER_ALT_ACC_4",
            "buyer_phone_hash": shared_fraud_phone,
            "address_hash": shared_fraud_addr,
            "merchant_id": "MERCH_FRESH_03",
            "category": "fresh",
            "paid_amount": "35.00",
            "shipping_fee": "0.00",
            "has_return_insur": False,
            "product_snapshot": {"title": "云南蓝莓 4盒装", "seven_day_return": False},
            "delivered_at": now - timedelta(hours=6),
        },
    ]

    for o in orders:
        await repo.upsert_order(o)

    # 4. Seed logistics + physical weight records
    logistics = [
        {"waybill_no": "SF-HIST-889901", "order_id": "ORD-HIST-001", "direction": "OUTBOUND", "weight_grams": 1150, "signed_at": now - timedelta(days=14)},
        {"waybill_no": "JD-1001-OUT", "order_id": "ORD-1001", "direction": "OUTBOUND", "weight_grams": 620, "signed_at": now - timedelta(hours=5)},
        {"waybill_no": "SF-2001-OUT", "order_id": "ORD-2001", "direction": "OUTBOUND", "weight_grams": 980, "signed_at": now - timedelta(days=2)},
        {"waybill_no": "YT-2002-OUT", "order_id": "ORD-2002", "direction": "OUTBOUND", "weight_grams": 540, "signed_at": now - timedelta(hours=10)},
        # ORD-3001: Shipped 480g, Returned 110g -> 77% weight drop (EMPTY PARCEL FRAUD!)
        {"waybill_no": "SF-3001-OUT", "order_id": "ORD-3001", "direction": "OUTBOUND", "weight_grams": 480, "signed_at": now - timedelta(days=3)},
        {"waybill_no": "SF-3001-RET", "order_id": "ORD-3001", "direction": "RETURN", "weight_grams": 110, "signed_at": now - timedelta(hours=2)},
        {"waybill_no": "SF-4001-OUT", "order_id": "ORD-4001", "direction": "OUTBOUND", "weight_grams": 2650, "signed_at": now - timedelta(hours=8)},
        {"waybill_no": "SF-5001-OUT", "order_id": "ORD-5001", "direction": "OUTBOUND", "weight_grams": 1020, "signed_at": now - timedelta(days=1)},
        {"waybill_no": "SF-5002-OUT", "order_id": "ORD-5002", "direction": "OUTBOUND", "weight_grams": 1050, "signed_at": now - timedelta(days=1)},
        {"waybill_no": "SF-4002-OUT", "order_id": "ORD-4002", "direction": "OUTBOUND", "weight_grams": 520, "signed_at": now - timedelta(hours=6)},
    ]
    for lr in logistics:
        await repo.upsert_logistics(lr)

    # 5. Seed IM messages (merchant explicitly promises free return shipping on ORD-2001!)
    await repo.clear_im_messages("ORD-2001")
    await repo.insert_im_message("ORD-2001", "BUYER", "请问这双跑鞋如果有溢胶或小瑕疵，退货运费怎么算？", now - timedelta(days=4))
    await repo.insert_im_message("ORD-2001", "MERCHANT", "亲放心下单！只要收到有任何瑕疵或溢胶，我们全额包来回运费，绝不让您多花一分钱！", now - timedelta(days=4, minutes=-2))

    await repo.clear_im_messages("ORD-3001")
    await repo.insert_im_message("ORD-3001", "MERCHANT", "亲，高价值手机拆封激活后无质量问题不支持退货，且退回需保持原包装及配件完整称重核验。", now - timedelta(days=3))

    # 6. Seed historical fraud image fingerprint (from ORD-HIST-001)
    hist_path = Path(img_specs["img_hist_rotten_cherry"]["file_path"])
    await repo.save_image_fingerprint(
        {
            "image_id": "img_hist_rotten_cherry",
            "dispute_id": "DSP-HIST-001",
            "order_id": "ORD-HIST-001",
            "buyer_id": "BUYER_HIST_99",
            "file_path": str(hist_path),
            "phash": compute_phash(hist_path),
            "visual_embedding": compute_visual_embedding(hist_path),
            "metadata": img_specs["img_hist_rotten_cherry"],
            "created_at": now - timedelta(days=12),
        }
    )

    # 7. Seed cross-order serial refunder entity risk memory on shared_fraud_addr
    existing_risk = await repo.query_entity_risk_memories([("ADDRESS_HASH", shared_fraud_addr)], include_inactive=True)
    if not existing_risk:
        em_svc = EntityRiskMemoryService(repo)
        await em_svc.upsert_risk_fact(
            entity_type="ADDRESS_HASH",
            entity_id=shared_fraud_addr,
            risk_tag="SERIAL_REFUNDER",
            fact_summary="近30天同收货地址跨4个不同账号以生鲜坏果为由高频申请仅退款",
        )
        # Boost occurrence_count to 4 for realistic demo
        mems = await repo.query_entity_risk_memories([("ADDRESS_HASH", shared_fraud_addr)])
        if mems:
            m = mems[0]
            m["occurrence_count"] = 4
            m["embedding"] = None
            await repo.upsert_entity_risk_memory(m)

    return {
        "orders": len(orders),
        "logistics": len(logistics),
        "policies": policy_count,
        "images": len(img_specs),
    }


async def _main() -> None:
    try:
        summary = await seed_all()
        print("Seed completed:", summary)
    finally:
        await reset_repo_singleton()


if __name__ == "__main__":
    asyncio.run(_main())
