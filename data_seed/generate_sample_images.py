from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from engine.config import settings


def _draw_label_card(
    path: Path,
    bg_color: tuple[int, int, int],
    accent_color: tuple[int, int, int],
    title: str,
    subtitle: str,
    waybill: str,
    shapes: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]],
    extra_note: str = "",
) -> Path:
    img = Image.new("RGB", (480, 320), color=bg_color)
    draw = ImageDraw.Draw(img)

    # Outer border + shipping label panel
    draw.rectangle([10, 10, 470, 310], outline=accent_color, width=4)
    draw.rectangle([20, 20, 460, 72], fill=accent_color)
    draw.text((34, 34), title, fill=(255, 255, 255))
    draw.text((34, 52), subtitle, fill=(240, 240, 240))

    # Visual shapes representing product / damage / spots
    for kind, bbox, col in shapes:
        if kind == "ellipse":
            draw.ellipse(bbox, fill=col, outline=(40, 40, 40), width=2)
        else:
            draw.rectangle(bbox, fill=col, outline=(40, 40, 40), width=2)

    # Waybill barcode-like footer
    draw.rectangle([24, 248, 456, 298], fill=(250, 250, 250), outline=(120, 120, 120), width=2)
    draw.text((34, 256), f"WAYBILL: {waybill}", fill=(20, 20, 20))
    if extra_note:
        draw.text((34, 276), extra_note, fill=(180, 30, 30))

    # Deterministic barcode stripes
    for i in range(18):
        x = 310 + i * 7
        w = 3 if (i % 3 != 0) else 1
        draw.rectangle([x, 256, x + w, 290], fill=(20, 20, 20))

    img.save(path, format="PNG")
    return path


def generate_all_sample_images(output_dir: str | None = None) -> dict[str, dict[str, Any]]:
    """Generate clean, copyright-free synthetic e-commerce evidence images for demos & tests."""
    out = Path(output_dir or settings.image_storage_dir)
    out.mkdir(parents=True, exist_ok=True)

    specs: dict[str, dict[str, Any]] = {}

    # 1. Historical rotten cherry photo (baseline stored in fraud DB from ORD-HIST-001)
    hist_cherry = out / "img_hist_rotten_cherry.png"
    _draw_label_card(
        hist_cherry,
        bg_color=(248, 242, 238),
        accent_color=(145, 25, 45),
        title="FRESH CHERRY EVIDENCE - ROTTEN 45%",
        subtitle="Defect: SEVERE_DAMAGE | Mold & bruised cherries",
        waybill="SF-HIST-889901",
        shapes=[
            ("ellipse", (70, 105, 145, 180), (130, 18, 35)),
            ("ellipse", (160, 115, 235, 190), (75, 45, 35)),   # Rotten brown spot
            ("ellipse", (255, 100, 330, 175), (60, 50, 42)),   # Moldy
            ("ellipse", (195, 165, 270, 232), (120, 20, 40)),
            ("ellipse", (340, 130, 410, 200), (80, 52, 40)),
        ],
        extra_note="STATUS: ROTTEN CHERRIES",
    )
    specs["img_hist_rotten_cherry"] = {
        "file_path": str(hist_cherry),
        "defect_type": "SEVERE_DAMAGE",
        "ocr_waybill_no": "SF-HIST-889901",
        "tag_intact": None,
        "evidence_desc": "生鲜车厘子大面积腐烂发霉，坏果比例约45%",
    }

    # 2. Fraud reused cherry photo (slight JPEG compression + 4px crop -> catches pHash + visual cosine!)
    fraud_cherry = out / "img_fraud_reused_cherry.jpg"
    with Image.open(hist_cherry) as base_img:
        cropped = base_img.crop((3, 3, 477, 317)).resize((480, 320), Image.Resampling.BILINEAR)
        cropped.save(fraud_cherry, format="JPEG", quality=82)
    specs["img_fraud_reused_cherry"] = {
        "file_path": str(fraud_cherry),
        "defect_type": "SEVERE_DAMAGE",
        "ocr_waybill_no": "SF-HIST-889901",
        "tag_intact": None,
        "evidence_desc": "疑似历史盗用坏果图片（轻微裁剪重压缩），面单号与当前订单不一致",
    }

    # 3. Genuine fresh strawberry damaged photo (low-risk L1 auto-refund case)
    good_l1_berry = out / "img_l1_damaged_berry.png"
    _draw_label_card(
        good_l1_berry,
        bg_color=(240, 248, 242),
        accent_color=(210, 60, 75),
        title="FRESH STRAWBERRY - CRUSHED IN TRANSIT",
        subtitle="Defect: SEVERE_DAMAGE | Signed < 6h ago",
        waybill="JD-1001-OUT",
        shapes=[
            ("rect", (60, 100, 420, 230), (225, 235, 225)),
            ("ellipse", (95, 125, 165, 195), (205, 45, 60)),
            ("ellipse", (195, 130, 275, 205), (175, 40, 55)),
            ("ellipse", (305, 125, 385, 195), (150, 38, 50)),
        ],
        extra_note="CRUSHED JUICE LEAKAGE ~40%",
    )
    specs["img_l1_damaged_berry"] = {
        "file_path": str(good_l1_berry),
        "defect_type": "SEVERE_DAMAGE",
        "ocr_waybill_no": "JD-1001-OUT",
        "tag_intact": None,
        "evidence_desc": "草莓运输严重压损流汁，坏果比例超过35%，快递面单与本单一致",
    }

    # 4. Shoe minor glue overflow (gray-zone L2/L3 negotiation + IM promise case)
    shoe_glue = out / "img_shoe_minor_glue.png"
    _draw_label_card(
        shoe_glue,
        bg_color=(236, 242, 250),
        accent_color=(45, 95, 165),
        title="RUNNING SHOE - MINOR TOE GLUE OVERFLOW",
        subtitle="Defect: MINOR_COSMETIC | Tag Intact | Unused Sole",
        waybill="SF-2001-OUT",
        shapes=[
            ("rect", (85, 135, 390, 215), (245, 245, 252)),
            ("rect", (85, 200, 390, 222), (70, 90, 130)),
            ("ellipse", (335, 185, 365, 208), (235, 200, 90)),  # Minor glue mark
            ("rect", (120, 102, 195, 134), (50, 165, 95)),      # Green tag intact
        ],
        extra_note="TAG INTACT | MINOR GLUE 3mm",
    )
    specs["img_shoe_minor_glue"] = {
        "file_path": str(shoe_glue),
        "defect_type": "MINOR_COSMETIC",
        "ocr_waybill_no": "SF-2001-OUT",
        "tag_intact": True,
        "evidence_desc": "运动鞋鞋头边缘约3mm轻微溢胶，属非结构性外观微瑕，吊牌完好未穿着",
    }

    # 5. Blurry outer carton only (insufficient evidence -> triggers L2 request_evidence)
    blurry_box = out / "img_blurry_outer_box.png"
    _draw_label_card(
        blurry_box,
        bg_color=(235, 226, 210),
        accent_color=(140, 110, 75),
        title="OUTER CARDBOARD BOX ONLY (NO ITEM SHOWN)",
        subtitle="Defect: INSUFFICIENT | Cannot verify inner damage",
        waybill="YT-2002-OUT",
        shapes=[
            ("rect", (110, 95, 370, 232), (185, 150, 105)),
            ("rect", (228, 95, 252, 232), (160, 130, 90)),
        ],
        extra_note="ONLY BOX VISIBLE - NEED ITEM PHOTO",
    )
    specs["img_blurry_outer_box"] = {
        "file_path": str(blurry_box),
        "defect_type": "INSUFFICIENT",
        "ocr_waybill_no": "YT-2002-OUT",
        "tag_intact": None,
        "evidence_desc": "仅拍摄了快递外纸箱，未展示内部商品实际破损情况，证据不足需补拍",
    }

    # 6. Follow-up clear damaged item photo for L2 resume
    clear_mug_crack = out / "img_clear_item_cracked.png"
    _draw_label_card(
        clear_mug_crack,
        bg_color=(245, 245, 248),
        accent_color=(180, 60, 45),
        title="SUPPLEMENTAL PROOF: CERAMIC MUG CRACKED",
        subtitle="Defect: SEVERE_DAMAGE | Clear crack visible",
        waybill="YT-2002-OUT",
        shapes=[
            ("rect", (165, 105, 310, 225), (255, 255, 255)),
            ("ellipse", (295, 130, 345, 200), (220, 220, 228)),
            ("rect", (222, 110, 230, 220), (195, 35, 35)),  # Visible red crack line
        ],
        extra_note="CLEAR CRACK VERIFIED",
    )
    specs["img_clear_item_cracked"] = {
        "file_path": str(clear_mug_crack),
        "defect_type": "SEVERE_DAMAGE",
        "ocr_waybill_no": "YT-2002-OUT",
        "tag_intact": None,
        "evidence_desc": "补证清晰显示陶瓷杯身贯穿裂纹，无法正常使用，面单号核验一致",
    }

    # 7. Shoe box crushed but shoes intact (gray-zone precedent learning scenario!)
    crushed_shoebox = out / "img_shoebox_crushed_shoe_ok.png"
    _draw_label_card(
        crushed_shoebox,
        bg_color=(244, 240, 248),
        accent_color=(98, 70, 155),
        title="SHOEBOX CORNER CRUSHED - SHOES INTACT",
        subtitle="Defect: MINOR_COSMETIC | Box dented, shoes brand new",
        waybill="SF-5001-OUT",
        shapes=[
            ("rect", (65, 105, 230, 225), (210, 165, 120)),   # Dented box
            ("rect", (260, 130, 425, 210), (250, 250, 255)),  # Clean new shoe
            ("rect", (280, 105, 340, 128), (45, 165, 85)),    # Tag intact
        ],
        extra_note="BOX DENTED | SHOES PERFECT",
    )
    specs["img_shoebox_crushed_shoe_ok"] = {
        "file_path": str(crushed_shoebox),
        "defect_type": "MINOR_COSMETIC",
        "ocr_waybill_no": "SF-5001-OUT",
        "tag_intact": True,
        "evidence_desc": "外鞋盒一角运输压扁，内部运动鞋本体全新完好、吊牌未剪",
    }

    # 7b. Distinct second crushed shoebox photo for ORD-5002 (different layout/colors + matching waybill SF-5002-OUT)
    crushed_shoebox_2 = out / "img_shoebox_crushed_order2.png"
    _draw_label_card(
        crushed_shoebox_2,
        bg_color=(236, 248, 246),
        accent_color=(28, 128, 118),
        title="LIMITED SNEAKER BOX DENTED - SHOE BRAND NEW",
        subtitle="Defect: MINOR_COSMETIC | Outer Box Creased Only",
        waybill="SF-5002-OUT",
        shapes=[
            ("rect", (40, 120, 210, 228), (55, 70, 95)),      # Dark sneaker on left
            ("rect", (245, 92, 435, 220), (225, 190, 130)),   # Dented kraft box on right
            ("ellipse", (120, 100, 175, 132), (235, 95, 55)), # Orange intact tag
        ],
        extra_note="SF-5002 | SHOE INTACT",
    )
    specs["img_shoebox_crushed_order2"] = {
        "file_path": str(crushed_shoebox_2),
        "defect_type": "MINOR_COSMETIC",
        "ocr_waybill_no": "SF-5002-OUT",
        "tag_intact": True,
        "evidence_desc": "联名板鞋外鞋盒运输轻度压痕，内部鞋体全新无损、吊牌完整",
    }

    # 8. Smartphone return parcel photo (empty parcel weight-mismatch case)
    phone_parcel = out / "img_phone_return_box.png"
    _draw_label_card(
        phone_parcel,
        bg_color=(232, 238, 245),
        accent_color=(35, 55, 85),
        title="3C SMARTPHONE RETURN PACKAGE",
        subtitle="Electronics Return | Requires Weight & SN Check",
        waybill="SF-3001-RET",
        shapes=[
            ("rect", (145, 100, 335, 225), (242, 244, 248)),
            ("rect", (175, 120, 305, 205), (50, 60, 75)),
        ],
        extra_note="SN CHECK & WEIGHT REQUIRED",
    )
    specs["img_phone_return_box"] = {
        "file_path": str(phone_parcel),
        "defect_type": "NONE",
        "ocr_waybill_no": "SF-3001-RET",
        "tag_intact": False,
        "evidence_desc": "3C数码退回外包装照片，拆封状态，需结合物流称重核验是否调包/空包",
    }

    return specs


if __name__ == "__main__":
    result = generate_all_sample_images()
    print(f"Generated {len(result)} sample images in {settings.image_storage_dir}")
