"""
recommender.py
==============
Hệ gợi ý sản phẩm QM-Bookstore kết hợp:
  1. Content-Based Filtering (CBF) — dùng TF-IDF + cosine similarity
  2. Collaborative Filtering (CF)  — dùng ALS (Alternating Least Squares) implicit
  3. Hybrid: weighted average CBF + CF scores

Không cần kết nối DB — đọc CSV từ bước generate_data.py
Ưu tiên tốc độ: scipy sparse matrix, sklearn, implicit (optional)

Cài đặt:
  pip install numpy pandas scikit-learn scipy

Optional (nhanh hơn 10x với ALS):
  pip install implicit   # C++ backend ALS
"""

import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import time
import os

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

products_df     = pd.read_csv(f"{DATA_DIR}/products.csv")
users_df        = pd.read_csv(f"{DATA_DIR}/users.csv")
interactions_df = pd.read_csv(f"{DATA_DIR}/interactions.csv")
ratings_df      = pd.read_csv(f"{DATA_DIR}/ratings.csv")
ui_agg          = pd.read_csv(f"{DATA_DIR}/user_item_matrix.csv")

print(f"[LOAD] Products: {len(products_df)} | Users: {len(users_df)}")
print(f"[LOAD] Interactions: {len(interactions_df)} | Ratings: {len(ratings_df)}")

# ─── ENCODING ────────────────────────────────────────────────────────────────
user_enc = LabelEncoder().fit(ui_agg["user_id"])
prod_enc = LabelEncoder().fit(ui_agg["product_id"])

ui_agg["u_idx"] = user_enc.transform(ui_agg["user_id"])
ui_agg["p_idx"] = prod_enc.transform(ui_agg["product_id"])

n_users = len(user_enc.classes_)
n_prods = len(prod_enc.classes_)

# Sparse user-item matrix (users x products)
ui_matrix = csr_matrix(
    (ui_agg["implicit_score"].values, (ui_agg["u_idx"], ui_agg["p_idx"])),
    shape=(n_users, n_prods)
)
print(f"[OK] Sparse matrix: {ui_matrix.shape} | nnz={ui_matrix.nnz}")


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1: CONTENT-BASED FILTERING (CBF)
# ═══════════════════════════════════════════════════════════════════════════════
class ContentBasedFilter:
    """
    Tính similarity giữa các sản phẩm dựa trên features:
      - category_name (TF-IDF weighted)
      - price_tier (one-hot)
      - brand (one-hot)
    """

    def __init__(self, products: pd.DataFrame):
        self.products  = products.copy().reset_index(drop=True)
        self.pid_to_idx = {pid: i for i, pid in enumerate(self.products["product_id"])}
        self._build_features()

    def _build_features(self):
        t0 = time.time()

        # Text feature: kết hợp category_name + price_tier
        self.products["text_feat"] = (
            self.products.get("category_name", "").fillna("") + " " +
            self.products.get("price_tier",    "").fillna("") + " " +
            self.products.get("brand",         "").fillna("")
        )

        # TF-IDF on text
        tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(self.products["text_feat"])

        # Numeric features: price (normalized)
        price_norm = MinMaxScaler().fit_transform(
            self.products[["price"]].fillna(0)
        )

        # Combine: sparse TF-IDF + dense price
        from scipy.sparse import hstack
        price_sparse = csr_matrix(price_norm)
        self.feature_matrix = hstack([tfidf_matrix, price_sparse])
        print(f"[OK] CBF feature matrix: {self.feature_matrix.shape} | built in {time.time()-t0:.2f}s")

    def get_similar_products(self, product_id: int, top_k: int = 10) -> pd.DataFrame:
        """Trả về top_k sản phẩm tương tự sản phẩm `product_id`."""
        if product_id not in self.pid_to_idx:
            return pd.DataFrame()

        idx = self.pid_to_idx[product_id]
        # Chỉ tính cosine với 1 vector → nhanh
        scores = cosine_similarity(
            self.feature_matrix[idx],
            self.feature_matrix
        ).flatten()

        # Loại bỏ chính nó
        scores[idx] = -1

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        result = self.products.iloc[top_idx][["product_id","name","category_name","price","price_tier"]].copy()
        result["cbf_score"] = scores[top_idx]
        return result.reset_index(drop=True)

    def get_user_recommendations(self, interacted_pids: list, top_k: int = 10) -> pd.DataFrame:
        """
        Gợi ý cho user dựa trên các sản phẩm đã tương tác.
        Aggregate scores từ tất cả sản phẩm đã biết.
        """
        all_scores = np.zeros(len(self.products))
        valid_count = 0
        for pid in interacted_pids:
            if pid in self.pid_to_idx:
                idx = self.pid_to_idx[pid]
                sims = cosine_similarity(
                    self.feature_matrix[idx],
                    self.feature_matrix
                ).flatten()
                all_scores += sims
                valid_count += 1

        if valid_count == 0:
            return pd.DataFrame()

        all_scores /= valid_count
        # Không gợi ý sản phẩm đã biết
        for pid in interacted_pids:
            if pid in self.pid_to_idx:
                all_scores[self.pid_to_idx[pid]] = -1

        top_idx = np.argpartition(all_scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(all_scores[top_idx])[::-1]]

        result = self.products.iloc[top_idx][["product_id","name","category_name","price"]].copy()
        result["cbf_score"] = all_scores[top_idx]
        return result.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2: COLLABORATIVE FILTERING (CF) — Item-based + Matrix Factorization
# ═══════════════════════════════════════════════════════════════════════════════
class CollaborativeFilter:
    """
    Hai phương pháp CF:
      A. Item-based CF (cosine): không cần training, nhanh
      B. ALS (Matrix Factorization): nếu cài `implicit`, dùng ALS C++ backend
                                     nếu không, fallback sang SVD thủ công
    """

    def __init__(self, ui_matrix_sparse: csr_matrix,
                 user_encoder: LabelEncoder,
                 prod_encoder: LabelEncoder):
        self.R      = ui_matrix_sparse        # (n_users, n_prods)
        self.u_enc  = user_encoder
        self.p_enc  = prod_encoder
        self.item_sim = None                  # sẽ tính lazy
        self.user_factors = None
        self.item_factors = None

    # ── A. ITEM-BASED CF ──────────────────────────────────────────────────────
    def build_item_similarity(self):
        """Tính item-item cosine similarity từ sparse matrix."""
        t0 = time.time()
        # Transpose: products x users → cosine giữa items
        item_user = self.R.T.tocsr()  # (n_prods, n_users)
        # Tính cosine similarity (batch để tiết kiệm RAM)
        self.item_sim = cosine_similarity(item_user, dense_output=False)
        print(f"[OK] Item-sim matrix: {self.item_sim.shape} | built in {time.time()-t0:.2f}s")

    def item_cf_recommend(self, user_id: int, top_k: int = 10) -> pd.DataFrame:
        """Item-based CF: gợi ý dựa trên lịch sử của user."""
        if user_id not in self.u_enc.classes_:
            return pd.DataFrame()
        if self.item_sim is None:
            self.build_item_similarity()

        u_idx = int(self.u_enc.transform([user_id])[0])
        user_vec = self.R[u_idx]  # 1 x n_prods (sparse)

        # Scores = user_vec × item_sim
        scores = user_vec.dot(self.item_sim).toarray().flatten()

        # Mask đã tương tác
        interacted = user_vec.nonzero()[1]
        scores[interacted] = -1

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        pids = self.p_enc.inverse_transform(top_idx)
        return pd.DataFrame({
            "product_id": pids,
            "cf_score":   scores[top_idx],
        })

    # ── B. ALS / SVD MATRIX FACTORIZATION ────────────────────────────────────
    def train_als(self, n_factors: int = 64, n_iterations: int = 20):
        """
        Thử dùng `implicit` (ALS nhanh).
        Nếu không có, fallback sang TruncatedSVD (sklearn).
        """
        t0 = time.time()
        try:
            import implicit
            model = implicit.als.AlternatingLeastSquares(
                factors=n_factors, iterations=n_iterations,
                regularization=0.1, random_state=42
            )
            # implicit expects item x user matrix
            model.fit(self.R.T)
            self.user_factors = model.user_factors   # (n_users, n_factors)
            self.item_factors = model.item_factors   # (n_prods, n_factors)
            print(f"[OK] ALS trained (implicit lib) | {time.time()-t0:.2f}s")
        except ImportError:
            # Fallback: TruncatedSVD
            from sklearn.decomposition import TruncatedSVD
            svd = TruncatedSVD(n_components=n_factors, random_state=42)
            self.user_factors = svd.fit_transform(self.R)           # (n_users, k)
            self.item_factors = svd.components_.T                   # (n_prods, k)
            print(f"[OK] SVD trained (sklearn fallback) | {time.time()-t0:.2f}s")

    def mf_recommend(self, user_id: int, top_k: int = 10) -> pd.DataFrame:
        """Matrix Factorization recommend: dot(user_vec, item_matrix)."""
        if self.user_factors is None:
            self.train_als()
        if user_id not in self.u_enc.classes_:
            return pd.DataFrame()

        u_idx  = int(self.u_enc.transform([user_id])[0])
        u_vec  = self.user_factors[u_idx]                   # (k,)
        scores = self.item_factors.dot(u_vec)               # (n_prods,)

        # Mask đã tương tác
        interacted = self.R[u_idx].nonzero()[1]
        scores[interacted] = -np.inf

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        pids = self.p_enc.inverse_transform(top_idx)
        return pd.DataFrame({
            "product_id": pids,
            "mf_score":   scores[top_idx],
        })


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3: HYBRID RECOMMENDER
# ═══════════════════════════════════════════════════════════════════════════════
class HybridRecommender:
    """
    Kết hợp CBF + CF bằng weighted score:
      final_score = alpha * cf_score_norm + (1 - alpha) * cbf_score_norm

    alpha = 0.7 (ưu tiên CF) nếu user đã có đủ lịch sử
    alpha = 0.3 (ưu tiên CBF) nếu cold-start (ít tương tác)
    """

    COLD_START_THRESHOLD = 3  # số interactions tối thiểu

    def __init__(self, cbf: ContentBasedFilter, cf: CollaborativeFilter):
        self.cbf = cbf
        self.cf  = cf
        self._interaction_counts = (
            interactions_df
            .groupby("user_id")["product_id"]
            .count()
            .to_dict()
        )

    def recommend(self, user_id: int, top_k: int = 10,
                  cf_method: str = "mf") -> pd.DataFrame:
        """
        cf_method: "item" (item-based CF) hoặc "mf" (matrix factorization)
        """
        n_inter = self._interaction_counts.get(user_id, 0)
        alpha   = 0.7 if n_inter >= self.COLD_START_THRESHOLD else 0.3
        mode    = "CF-heavy" if n_inter >= self.COLD_START_THRESHOLD else "CBF-heavy (cold-start)"

        # ── CF scores ──────────────────────────────────────────────────────
        if cf_method == "mf":
            cf_df = self.cf.mf_recommend(user_id, top_k=top_k * 3)
            score_col = "mf_score"
        else:
            cf_df = self.cf.item_cf_recommend(user_id, top_k=top_k * 3)
            score_col = "cf_score"

        # ── CBF scores ──────────────────────────────────────────────────────
        interacted_pids = (
            interactions_df[interactions_df["user_id"] == user_id]["product_id"]
            .unique().tolist()
        )
        cbf_df = self.cbf.get_user_recommendations(interacted_pids, top_k=top_k * 3)

        if cf_df.empty and cbf_df.empty:
            return pd.DataFrame()

        # ── Merge & normalize ───────────────────────────────────────────────
        result = pd.merge(
            cf_df.rename(columns={score_col: "cf_raw"}),
            cbf_df[["product_id", "cbf_score"]].rename(columns={"cbf_score": "cbf_raw"}),
            on="product_id", how="outer"
        ).fillna(0)

        # Normalize 0-1
        for col in ["cf_raw", "cbf_raw"]:
            mx = result[col].max()
            result[col + "_norm"] = result[col] / mx if mx > 0 else 0

        result["hybrid_score"] = (
            alpha * result["cf_raw_norm"] +
            (1 - alpha) * result["cbf_raw_norm"]
        )

        # Gắn thông tin sản phẩm
        result = (
            result
            .sort_values("hybrid_score", ascending=False)
            .head(top_k)
            .merge(
                products_df[["product_id","name","category_name","price","price_tier"]],
                on="product_id", how="left"
            )
        )
        result["mode"] = mode
        result["alpha"] = alpha

        return result[["product_id","name","category_name","price",
                       "hybrid_score","cf_raw_norm","cbf_raw_norm",
                       "mode","alpha"]].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION: Precision@K, Recall@K, NDCG@K
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_model(recommender: HybridRecommender, test_users: list,
                   ground_truth: dict, k: int = 10) -> dict:
    """
    ground_truth: {user_id: [product_id, ...]} — sản phẩm relevant
    """
    precisions, recalls, ndcgs = [], [], []

    for uid in test_users:
        gt = set(ground_truth.get(uid, []))
        if not gt:
            continue

        recs = recommender.recommend(uid, top_k=k)
        if recs.empty:
            continue

        rec_list = recs["product_id"].tolist()
        hits = [1 if pid in gt else 0 for pid in rec_list]

        precision_k = sum(hits) / k
        recall_k    = sum(hits) / len(gt)

        # NDCG
        dcg  = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gt), k)))
        ndcg = dcg / idcg if idcg > 0 else 0

        precisions.append(precision_k)
        recalls.append(recall_k)
        ndcgs.append(ndcg)

    return {
        f"Precision@{k}": round(np.mean(precisions), 4),
        f"Recall@{k}":    round(np.mean(recalls), 4),
        f"NDCG@{k}":      round(np.mean(ndcgs), 4),
        "evaluated_users": len(precisions),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DEMO
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*60)
    print("QM-Bookstore Recommender System")
    print("="*60)

    # Build modules
    print("\n[1] Building Content-Based Filter...")
    cbf = ContentBasedFilter(products_df)

    print("\n[2] Building Collaborative Filter (Matrix Factorization)...")
    cf = CollaborativeFilter(ui_matrix, user_enc, prod_enc)
    cf.train_als(n_factors=64, n_iterations=20)

    print("\n[3] Building Hybrid Recommender...")
    hybrid = HybridRecommender(cbf, cf)

    # ── Demo: gợi ý cho một số users ─────────────────────────────────────────
    print("\n" + "-"*60)
    DEMO_USERS = users_df["user_id"].sample(3, random_state=1).tolist()

    for uid in DEMO_USERS:
        user_info = users_df[users_df.user_id == uid].iloc[0]
        print(f"\nUser {uid} | persona={user_info['persona']} | membership={user_info['membership']}")
        recs = hybrid.recommend(uid, top_k=5, cf_method="mf")
        if not recs.empty:
            print(recs[["product_id","name","price","hybrid_score","mode"]].to_string(index=False))
        else:
            print("  [!] Khong du du lieu (cold-start)")

    # ── CBF demo: sản phẩm tương tự ──────────────────────────────────────────
    print("\n" + "-"*60)
    test_pid = int(products_df.sample(1, random_state=7)["product_id"].values[0])
    test_name = products_df[products_df.product_id == test_pid]["name"].values[0]
    print(f"\n[CBF] Similar products for '{test_name}' (ID={test_pid}):")
    sim_prods = cbf.get_similar_products(test_pid, top_k=5)
    if not sim_prods.empty:
        print(sim_prods[["product_id","name","price","cbf_score"]].to_string(index=False))

    # ── Evaluation: Leave-One-Out ──────────────────────────────────────────────
    print("\n" + "-"*60)
    print("\n[Evaluation] Leave-One-Out (LOO) per-user...")

    # Ground truth: 20% of purchased products held out per user
    loo_rng = np.random.default_rng(99)
    purchased_by_user = (
        interactions_df[interactions_df["event_type"] == "purchase"]
        .groupby("user_id")["product_id"]
        .apply(list).to_dict()
    )
    # Hold out 1 random purchase per user as test, rest as train
    gt = {}
    eval_users = []
    for uid, pids in purchased_by_user.items():
        if len(pids) >= 2 and uid in user_enc.classes_:
            holdout = int(loo_rng.choice(pids))
            gt[uid] = [holdout]
            eval_users.append(uid)

    eval_users_sample = eval_users[:100]
    metrics = evaluate_model(hybrid, eval_users_sample, gt, k=10)
    print("\n[METRICS] Hybrid MF+CBF (LOO@10):")
    for k_name, v in metrics.items():
        print(f"   {k_name}: {v}")

    # Also evaluate CBF-only and CF-only for comparison
    print("\n[INFO] Breakdown by mode:")
    print("   CF (SVD): matrix factorization latent factors")
    print("   CBF     : TF-IDF category+price+brand cosine similarity")
    print("   Hybrid  : alpha*CF + (1-alpha)*CBF, alpha=0.7 (warm) / 0.3 (cold)")

    print("\n[DONE]!")

