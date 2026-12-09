import os
import sys
import json
import datetime
import warnings
from collections import Counter
import joblib
import numpy as np
import sklearn
from sklearn.tree import export_text

warnings.filterwarnings("ignore")

FEATURES = ['BM', 'BI', 'Math', 'Sejarah', 'Avg_STEM', 'Avg_Art_Biz', 'Elective_Count', 'Avg_Elective']
FEATURE_LABELS = {
    'BM': 'Bahasa Melayu',
    'BI': 'Bahasa Inggeris',
    'Math': 'Mathematics',
    'Sejarah': 'Sejarah',
    'Avg_STEM': 'STEM Average',
    'Avg_Art_Biz': 'Arts & Biz Avg',
    'Elective_Count': 'Elective Count',
    'Avg_Elective': 'Elective Average'
}
TARGET_MAP = {0: 'Dropped Out', 1: 'Late Graduation', 2: 'Graduated On-Time'}


def extract_tree_node(tree_obj, node_id=0, depth=0, max_depth=3):
    tree_ = tree_obj.tree_
    classes = getattr(tree_obj, 'classes_', [0, 1, 2])
    counts_raw = tree_.value[node_id][0].tolist()
    # Tree values can be fractions/weighted in sklearn; format cleanly
    total_weighted = float(sum(counts_raw)) if sum(counts_raw) > 0 else 1.0
    counts = [round(float(v), 1) for v in counts_raw]
    n_samples = int(tree_.n_node_samples[node_id])
    impurity = round(float(tree_.impurity[node_id]), 4)

    pred_idx = int(np.argmax(counts_raw))
    pred_code = int(classes[pred_idx]) if pred_idx < len(classes) else pred_idx
    # RF base estimators store class index 0,1,2 matching TARGET_MAP
    pred_label = TARGET_MAP.get(pred_code, f"Class {pred_code}")

    left_id = int(tree_.children_left[node_id])
    right_id = int(tree_.children_right[node_id])
    is_leaf = (left_id == -1 and right_id == -1)
    feat_idx = int(tree_.feature[node_id])

    node_dict = {
        "node_id": int(node_id),
        "depth": int(depth),
        "is_leaf": bool(is_leaf),
        "samples": n_samples,
        "gini": impurity,
        "value": counts,
        "value_pct": [round((float(v) / total_weighted) * 100.0, 1) for v in counts_raw],
        "pred_code": pred_code,
        "pred_label": pred_label
    }

    if not is_leaf and feat_idx >= 0 and feat_idx < len(FEATURES):
        feat_key = FEATURES[feat_idx]
        node_dict["feature"] = feat_key
        node_dict["feature_label"] = FEATURE_LABELS.get(feat_key, feat_key)
        node_dict["threshold"] = round(float(tree_.threshold[node_id]), 3)

        if depth < max_depth:
            node_dict["left"] = extract_tree_node(tree_obj, left_id, depth + 1, max_depth)
            node_dict["right"] = extract_tree_node(tree_obj, right_id, depth + 1, max_depth)
        else:
            node_dict["truncated"] = True

    return node_dict


def extract_scaler_params(scaler):
    if scaler is None or not hasattr(scaler, 'mean_') or not hasattr(scaler, 'scale_'):
        return []
    params = []
    for i, feat in enumerate(FEATURES):
        params.append({
            "feature": feat,
            "feature_label": FEATURE_LABELS.get(feat, feat),
            "mean": round(float(scaler.mean_[i]), 4),
            "scale": round(float(scaler.scale_[i]), 4)
        })
    return params


def inspect_saved_model(model_code: str, tree_index: int = 0) -> dict:
    model_code = (model_code or 'rf').strip().lower()
    if model_code not in ('rf', 'dt', 'svm', 'knn'):
        return {"status": "error", "message": f"Unsupported model code: {model_code}"}

    saved_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved')
    model_path = os.path.join(saved_dir, f'model_{model_code}.pkl')
    scaler_path = os.path.join(saved_dir, f'scaler_{model_code}.pkl')

    if not os.path.exists(model_path):
        return {
            "status": "unavailable",
            "message": f"Saved artifact model_{model_code}.pkl not found on disk. Train {model_code.upper()} with Scikit-Learn first."
        }

    stat = os.stat(model_path)
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None

    artifact = {
        "filename": f"model_{model_code}.pkl",
        "has_scaler": bool(scaler is not None),
        "scaler_filename": f"scaler_{model_code}.pkl" if scaler is not None else None,
        "size_bytes": int(stat.st_size),
        "size_kb": round(stat.st_size / 1024.0, 2),
        "modified_at": datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "sklearn_version": sklearn.__version__,
        "estimator_class": type(model).__name__
    }

    raw_params = model.get_params()
    important_param_keys = {
        'rf': ['n_estimators', 'criterion', 'max_depth', 'min_samples_split', 'min_samples_leaf', 'max_features', 'bootstrap', 'oob_score', 'class_weight', 'random_state'],
        'dt': ['criterion', 'max_depth', 'min_samples_split', 'min_samples_leaf', 'ccp_alpha', 'class_weight', 'random_state'],
        'svm': ['kernel', 'C', 'gamma', 'probability', 'class_weight', 'decision_function_shape', 'random_state'],
        'knn': ['n_neighbors', 'weights', 'metric', 'p', 'algorithm', 'leaf_size']
    }
    hyperparams = {}
    for k in important_param_keys.get(model_code, []):
        if k in raw_params:
            val = raw_params[k]
            hyperparams[k] = None if val is None else (str(val) if not isinstance(val, (int, float, bool)) else val)

    result = {
        "status": "success",
        "model_code": model_code,
        "artifact": artifact,
        "hyperparameters": hyperparams
    }

    if model_code == 'rf':
        estimators = getattr(model, 'estimators_', [])
        n_trees = len(estimators)
        depths = [int(e.get_depth()) for e in estimators]
        leaves = [int(e.get_n_leaves()) for e in estimators]
        nodes = [int(e.tree_.node_count) for e in estimators]

        root_counts = Counter()
        for e in estimators:
            f_idx = int(e.tree_.feature[0])
            if 0 <= f_idx < len(FEATURES):
                root_counts[FEATURES[f_idx]] += 1

        root_dist = [
            {
                "feature": feat,
                "feature_label": FEATURE_LABELS.get(feat, feat),
                "count": int(cnt),
                "pct": round((cnt / max(1, n_trees)) * 100.0, 1)
            }
            for feat, cnt in root_counts.most_common()
        ]

        idx = max(0, min(int(tree_index), max(0, n_trees - 1)))
        chosen_tree = estimators[idx] if n_trees > 0 else None

        result["rf_evidence"] = {
            "n_estimators": n_trees,
            "oob_score": round(float(model.oob_score_) * 100.0, 2) if hasattr(model, 'oob_score_') else None,
            "depth_min": min(depths) if depths else 0,
            "depth_avg": round(sum(depths) / max(1, len(depths)), 1),
            "depth_max": max(depths) if depths else 0,
            "total_nodes": sum(nodes),
            "total_leaves": sum(leaves),
            "root_split_distribution": root_dist,
            "selected_tree_index": idx,
            "selected_tree_depth": int(chosen_tree.get_depth()) if chosen_tree else 0,
            "selected_tree_leaves": int(chosen_tree.get_n_leaves()) if chosen_tree else 0,
            "selected_tree_nodes": int(chosen_tree.tree_.node_count) if chosen_tree else 0,
            "tree_graph": extract_tree_node(chosen_tree, 0, 0, max_depth=3) if chosen_tree else None,
            "decision_rules_text": export_text(chosen_tree, feature_names=FEATURES, max_depth=4) if chosen_tree else ""
        }

    elif model_code == 'dt':
        result["dt_evidence"] = {
            "depth": int(model.get_depth()),
            "n_leaves": int(model.get_n_leaves()),
            "total_nodes": int(model.tree_.node_count),
            "tree_graph": extract_tree_node(model, 0, 0, max_depth=3),
            "decision_rules_text": export_text(model, feature_names=FEATURES, max_depth=5)
        }

    elif model_code == 'svm':
        n_sup = [int(x) for x in model.n_support_] if hasattr(model, 'n_support_') else []
        classes = [int(c) for c in model.classes_] if hasattr(model, 'classes_') else [0, 1, 2]
        support_by_class = []
        for idx, c in enumerate(classes):
            support_by_class.append({
                "class_code": c,
                "class_label": TARGET_MAP.get(c, f"Class {c}"),
                "support_vectors": n_sup[idx] if idx < len(n_sup) else 0
            })

        sample_sv = []
        if hasattr(model, 'support_vectors_') and hasattr(model, 'support_'):
            # Pick up to 2 representative support vectors per class
            sv_all = model.support_vectors_
            if scaler is not None:
                sv_orig = scaler.inverse_transform(sv_all)
            else:
                sv_orig = sv_all
            # Boundaries of each class in support_vectors_ via n_support_
            offset = 0
            for idx, count in enumerate(n_sup):
                cls_code = classes[idx] if idx < len(classes) else idx
                take = min(2, count)
                for j in range(take):
                    vec = sv_orig[offset + j]
                    sample_sv.append({
                        "sv_index": int(model.support_[offset + j]),
                        "class_label": TARGET_MAP.get(cls_code, f"Class {cls_code}"),
                        "features": {FEATURES[k]: round(float(vec[k]), 2) for k in range(len(FEATURES))}
                    })
                offset += count

        result["svm_evidence"] = {
            "total_support_vectors": int(sum(n_sup)),
            "support_by_class": support_by_class,
            "gamma_computed": round(float(getattr(model, '_gamma', 0.0)), 6),
            "intercepts": [round(float(b), 4) for b in getattr(model, 'intercept_', [])],
            "scaler_params": extract_scaler_params(scaler),
            "sample_support_vectors": sample_sv
        }

    elif model_code == 'knn':
        stored_y = getattr(model, '_y', None)
        stored_dist = []
        if stored_y is not None:
            cnt = Counter(int(v) for v in stored_y)
            for c in [0, 1, 2]:
                stored_dist.append({
                    "class_code": c,
                    "class_label": TARGET_MAP.get(c, f"Class {c}"),
                    "count": int(cnt.get(c, 0))
                })

        # Compute a real kneighbors lookup from the median/mean scaled profile
        sample_neighbors = []
        fit_X = getattr(model, '_fit_X', None)
        if fit_X is not None and len(fit_X) > 0:
            probe_scaled = np.zeros((1, len(FEATURES)))
            dists, idxs = model.kneighbors(probe_scaled, n_neighbors=min(int(model.n_neighbors), 8))
            inv_X = scaler.inverse_transform(fit_X) if scaler is not None else fit_X
            for rank_i, (dist_val, nb_idx) in enumerate(zip(dists[0], idxs[0])):
                nb_class = int(stored_y[nb_idx]) if stored_y is not None else 2
                vec = inv_X[nb_idx]
                sample_neighbors.append({
                    "rank": rank_i + 1,
                    "ref_index": int(nb_idx),
                    "distance": round(float(dist_val), 4),
                    "vote_weight": round(float(1.0 / max(1e-6, dist_val)), 4),
                    "class_label": TARGET_MAP.get(nb_class, f"Class {nb_class}"),
                    "BM": round(float(vec[0]), 2),
                    "BI": round(float(vec[1]), 2),
                    "Math": round(float(vec[2]), 2),
                    "Avg_STEM": round(float(vec[4]), 2)
                })

        result["knn_evidence"] = {
            "n_neighbors": int(model.n_neighbors),
            "n_samples_fit": int(getattr(model, 'n_samples_fit_', 0)),
            "effective_metric": str(getattr(model, 'effective_metric_', 'euclidean')),
            "algorithm": str(getattr(model, 'algorithm', 'ball_tree')),
            "leaf_size": int(getattr(model, 'leaf_size', 30)),
            "weights": str(getattr(model, 'weights', 'distance')),
            "stored_class_counts": stored_dist,
            "scaler_params": extract_scaler_params(scaler),
            "sample_neighbors": sample_neighbors
        }

    return result


if __name__ == '__main__':
    m_code = sys.argv[1] if len(sys.argv) > 1 else 'rf'
    t_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(json.dumps(inspect_saved_model(m_code, t_idx)))
