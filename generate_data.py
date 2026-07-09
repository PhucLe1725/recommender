"""
generate_data.py
================
Sinh dữ liệu tổng hợp cho hệ gợi ý sản phẩm QM-Bookstore (Hồng Hà).
KHÔNG cần kết nối PostgreSQL - toàn bộ in-memory, dùng numpy/pandas.

Cấu trúc DB tham khảo:
  - products  : id, category_id, name, price, brand, short_description
  - categories: id, name, parent_id
  - users     : id, membership_level (basic/silver/gold)
  - orders    : id, user_id, order_status
  - order_items: order_id, product_id, quantity, unit_price
  - product_reviews: product_id, user_id, rating (1-5)

Chiến lược sinh data nhanh:
  - Dùng numpy random với seed cố định → reproducible
  - Mô phỏng hành vi người dùng theo persona (student / office / teacher / parent)
  - Tín hiệu implicit: purchase (weight=5), cart (weight=2), view (weight=1)
  - Tín hiệu explicit: rating 1-5
"""

import sys
import numpy as np
import pandas as pd
import json
import os
from datetime import datetime, timedelta

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ─── CONFIG ─────────────────────────────────────────────────────────────────
SEED       = 42
N_USERS    = 500
N_PRODUCTS = 400
N_ORDERS   = 5000
N_REVIEWS  = 3000

rng = np.random.default_rng(SEED)

# ─── 1. CATEGORIES (phản ánh thật từ DB) ────────────────────────────────────
CATEGORIES = {
    1:  ("Văn phòng phẩm", None),
    2:  ("Đồ dùng học sinh", None),
    3:  ("Sách giáo khoa", None),
    4:  ("Bút", 1),
    5:  ("Sổ", 1),
    6:  ("Đồ dùng văn phòng", 1),
    7:  ("Giấy Văn Phòng", 1),
    100: ("Bút bi - Bút gel - Bút semi gel", 4),
    101: ("Bút Chì", 4),
    102: ("Bút Ký Cao Cấp", 4),
    103: ("Bút Highlight", 4),
    104: ("Bút Dạ Bảng", 4),
    105: ("Bút xóa", 4),
    106: ("Sổ Bìa Da", 5),
    107: ("Sổ Bìa Còng", 5),
    108: ("Sổ Lò Xo", 5),
    109: ("Sổ Bìa Bồi", 5),
    110: ("Vở Học Sinh", 2),
    111: ("Bút Học Sinh", 2),
    112: ("Dụng cụ học tập", 2),
    113: ("Họa Phẩm", 2),
    114: ("Sách thiếu nhi", 2),
    115: ("Balo - Túi Cặp", 2),
    153: ("Sách thiếu nhi", 3),
    154: ("Sách giáo khoa phổ thông", 3),
    156: ("Sách tham khảo", 3),
    158: ("Sách kỹ năng sống", 3),
}

cat_df = pd.DataFrame(
    [(cid, name, pid) for cid, (name, pid) in CATEGORIES.items()],
    columns=["category_id", "category_name", "parent_id"]
)

# ─── 2. PRODUCTS ─────────────────────────────────────────────────────────────
PRODUCT_TEMPLATES = [
    (100, "Bút bi Hồng Hà",           2000,   10000),
    (100, "Bút gel GP",                4000,   12000),
    (100, "Bút semi gel",              5000,   10000),
    (101, "Bút chì gỗ HB",            2000,    5000),
    (101, "Bút chì 2B",               2000,    5000),
    (101, "Bút chì kim",               7000,   15000),
    (102, "Bút ký cao cấp",          100000,  350000),
    (102, "Bút máy Kim Tinh",         200000,  400000),
    (103, "Bút dạ quang",              2000,   10000),
    (103, "Bút highlight pastel",      2500,    8000),
    (104, "Bút dạ bảng",               5000,   12000),
    (105, "Bút xóa",                   8000,   25000),
    (106, "Sổ da CK",                 25000,   90000),
    (107, "Sổ bìa còng Business",     80000,  200000),
    (108, "Sổ lò xo",                 15000,   50000),
    (109, "Sổ bìa bồi A4",            25000,   50000),
    (110, "Vở ô ly học sinh",          5000,   25000),
    (110, "Vở tập học sinh",           4000,   20000),
    (111, "Bút máy nét hoa",          15000,   50000),
    (112, "Thước kẻ",                  5000,   20000),
    (112, "Compa học sinh",           10000,   35000),
    (113, "Màu nước học sinh",        15000,   80000),
    (113, "Màu sáp",                  20000,   60000),
    (114, "Sách thiếu nhi song ngữ",  30000,   80000),
    (115, "Balo học sinh",           150000,  400000),
    (153, "Truyện tranh thiếu nhi",   25000,   60000),
    (154, "Sách giáo khoa lớp",       20000,   60000),
    (156, "Sách tham khảo toán",      40000,  120000),
    (158, "Sách kỹ năng sống",        45000,  150000),
]

products_list = []
pid = 1
n_per_cat = max(8, N_PRODUCTS // len(PRODUCT_TEMPLATES))
for tpl in PRODUCT_TEMPLATES:
    cat_id, name_prefix, p_min, p_max = tpl
    for i in range(n_per_cat):
        price = int(rng.integers(p_min // 100, p_max // 100)) * 100
        products_list.append({
            "product_id":   pid,
            "category_id":  cat_id,
            "name":         f"{name_prefix} #{i+1:03d}",
            "price":        float(price),
            "brand":        "HỒNG HÀ" if cat_id < 153 else "NXB",
            "stock":        int(rng.integers(0, 200)),
            "avg_rating":   round(float(rng.uniform(3.0, 5.0)), 1),
            "review_count": int(rng.integers(0, 300)),
        })
        pid += 1

products_df = pd.DataFrame(products_list)
N_PRODUCTS = len(products_df)
print(f"[OK] Products: {N_PRODUCTS}")

# ─── 3. USERS ────────────────────────────────────────────────────────────────
PERSONAS = ["student", "office_worker", "teacher", "parent"]
PERSONA_WEIGHTS = [0.40, 0.25, 0.20, 0.15]

PERSONA_PREF = {
    "student":      [100, 101, 110, 111, 112, 113, 114, 154],
    "office_worker":[100, 102, 104, 106, 107, 108, 7],
    "teacher":      [100, 101, 103, 106, 109, 110, 111, 154, 156],
    "parent":       [110, 111, 112, 113, 114, 115, 153, 158],
}

users_list = []
for uid in range(1, N_USERS + 1):
    persona  = str(rng.choice(PERSONAS, p=PERSONA_WEIGHTS))
    member   = str(rng.choice(["basic","silver","gold"], p=[0.65, 0.25, 0.10]))
    age_grp  = str(rng.choice(["teen","young_adult","adult","senior"],
                               p=[0.25, 0.35, 0.30, 0.10]))
    users_list.append({
        "user_id":    uid,
        "persona":    persona,
        "membership": member,
        "age_group":  age_grp,
        "points":     int(rng.integers(0, 10000)),
    })

users_df = pd.DataFrame(users_list)
print(f"[OK] Users: {N_USERS} | Personas: {users_df.persona.value_counts().to_dict()}")

# ─── 4. INTERACTIONS (Implicit feedback) ────────────────────────────────────
prod_cat = products_df.set_index("product_id")["category_id"].to_dict()
cat_products = {}
for p, c in prod_cat.items():
    cat_products.setdefault(c, []).append(p)

interactions = []
iid = 1
all_pids = list(prod_cat.keys())

for _, user in users_df.iterrows():
    uid      = int(user["user_id"])
    persona  = str(user["persona"])
    pref_cats = PERSONA_PREF[persona]
    n_base   = {"basic": 5, "silver": 15, "gold": 30}[str(user["membership"])]
    n_inter  = int(rng.integers(n_base, n_base * 4))

    for _ in range(n_inter):
        if rng.random() < 0.70 and pref_cats:
            cat  = int(rng.choice(pref_cats))
            pool = cat_products.get(cat, all_pids)
        else:
            pool = all_pids

        pid_chosen   = int(rng.choice(pool))
        event_type   = str(rng.choice(["purchase","cart","view"], p=[0.25, 0.30, 0.45]))
        weight_map   = {"purchase": 5, "cart": 2, "view": 1}
        weight       = max(1, weight_map[event_type] + int(rng.integers(-1, 2)))
        ts = (datetime(2025, 12, 1) + timedelta(
            days=int(rng.integers(0, 180)),
            hours=int(rng.integers(0, 24))
        )).strftime("%Y-%m-%d %H:%M:%S")

        interactions.append({
            "interaction_id": iid,
            "user_id":        uid,
            "product_id":     pid_chosen,
            "event_type":     event_type,
            "weight":         weight,
            "timestamp":      ts,
        })
        iid += 1

interactions_df = pd.DataFrame(interactions)
print(f"OK: Interactions: {len(interactions_df)} | Types: {interactions_df.event_type.value_counts().to_dict()}")

# ─── 5. RATINGS (Explicit feedback) ─────────────────────────────────────────
purchased = interactions_df[interactions_df["event_type"] == "purchase"][
    ["user_id", "product_id"]
].drop_duplicates()

review_mask = rng.random(len(purchased)) < 0.30
review_base = purchased[review_mask].copy().reset_index(drop=True)

ratings_list = []
for _, row in review_base.iterrows():
    uid     = int(row["user_id"])
    pid_r   = int(row["product_id"])
    persona = str(users_df[users_df.user_id == uid]["persona"].values[0])
    cid_r   = prod_cat.get(pid_r, -1)
    is_pref = cid_r in PERSONA_PREF.get(persona, [])
    rating  = int(rng.choice([3, 4, 4, 5, 5, 5]) if is_pref
                  else rng.choice([1, 2, 3, 3, 4, 5]))
    ts = (datetime(2025, 12, 1) + timedelta(days=int(rng.integers(1, 180)))).strftime("%Y-%m-%d %H:%M:%S")
    ratings_list.append({
        "user_id":    uid,
        "product_id": pid_r,
        "rating":     rating,
        "timestamp":  ts,
    })

ratings_df = pd.DataFrame(ratings_list).drop_duplicates(["user_id", "product_id"])
print(f"[OK] Ratings: {len(ratings_df)} | Avg: {ratings_df.rating.mean():.2f}")

# ─── 6. AGGREGATE USER-ITEM ──────────────────────────────────────────────────
ui_agg = (
    interactions_df
    .groupby(["user_id", "product_id"])["weight"]
    .sum().reset_index()
    .rename(columns={"weight": "implicit_score"})
)
max_score = ui_agg["implicit_score"].max()
ui_agg["implicit_score_norm"] = (ui_agg["implicit_score"] / max_score * 5).round(2)
sparsity_actual = 1 - len(ui_agg) / (N_USERS * N_PRODUCTS)
print(f"[OK] Sparsity: {sparsity_actual:.2%}")

# ─── 7. CONTENT FEATURES ────────────────────────────────────────────────────
products_feat = products_df.merge(cat_df, on="category_id", how="left")
price_bins   = [0, 5000, 15000, 50000, 150000, float("inf")]
price_labels = ["tier_1_budget","tier_2_low","tier_3_mid","tier_4_high","tier_5_premium"]
products_feat["price_tier"] = pd.cut(
    products_feat["price"], bins=price_bins, labels=price_labels
).astype(str)
products_feat["category_depth"] = products_feat["category_id"].apply(
    lambda x: 2 if x >= 100 else 1
)

# ─── 8. EXPORT ───────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)

products_feat.to_csv(f"{OUT_DIR}/products.csv",        index=False, encoding="utf-8-sig")
users_df.to_csv(f"{OUT_DIR}/users.csv",                index=False)
interactions_df.to_csv(f"{OUT_DIR}/interactions.csv",  index=False)
ratings_df.to_csv(f"{OUT_DIR}/ratings.csv",            index=False)
ui_agg.to_csv(f"{OUT_DIR}/user_item_matrix.csv",       index=False)
cat_df.to_csv(f"{OUT_DIR}/categories.csv",             index=False)

summary = {
    "n_users":        N_USERS,
    "n_products":     N_PRODUCTS,
    "n_interactions": len(interactions_df),
    "n_ratings":      len(ratings_df),
    "avg_rating":     round(float(ratings_df.rating.mean()), 2),
    "sparsity":       round(float(sparsity_actual), 4),
    "event_counts":   interactions_df.event_type.value_counts().to_dict(),
    "persona_counts": users_df.persona.value_counts().to_dict(),
    "membership":     users_df.membership.value_counts().to_dict(),
}
with open(f"{OUT_DIR}/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*55)
print("[DONE] Data exported to:", OUT_DIR)
print(json.dumps(summary, indent=2, ensure_ascii=False))
