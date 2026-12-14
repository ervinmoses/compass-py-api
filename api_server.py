import os
import asyncio
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import warnings
import joblib
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import io
import re
import sys

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

_MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)
from train_program_model import train_program_model_from_df, compute_program_suitability

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

warnings.filterwarnings("ignore")

# Avoid thread oversubscription on 1-2 vCPU cloud containers (e.g. Render free tier)
SAFE_N_JOBS = 1 if (os.cpu_count() or 1) <= 2 else -1

app = FastAPI(title="COMPASS+ Scikit-Learn ML Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
async def health_check():
    saved_dir = os.path.join(_MODELS_DIR, "saved")
    trained_models = []
    if os.path.isdir(saved_dir):
        trained_models = sorted(
            f.replace("model_", "").replace(".pkl", "")
            for f in os.listdir(saved_dir)
            if f.startswith("model_") and f.endswith(".pkl")
        )
    return {
        "status": "ok",
        "engine": "scikit_learn",
        "smote_available": SMOTE_AVAILABLE,
        "trained_models": trained_models,
    }

FEATURES = ['BM', 'BI', 'Math', 'Sejarah', 'Avg_STEM', 'Avg_Art_Biz', 'Elective_Count', 'Avg_Elective']
TARGET = 'Status_Code'
TARGET_MAP = {0: 'Dropped Out / Failed', 1: 'Late Graduation', 2: 'Graduation On Time'}

class TrainingData(BaseModel):
    model_code: str
    test_size: float
    data: List[Dict[str, Any]]

def normalize_class_counts(counter_obj):
    return {
        "0": int(counter_obj.get(0, 0)),
        "1": int(counter_obj.get(1, 0)),
        "2": int(counter_obj.get(2, 0))
    }

def balance_with_smote(X_train, y_train, step_log):
    dist = Counter(y_train)
    before_counts = normalize_class_counts(dist)
    step_log.append(f"Original class distribution: {dict(dist)}")

    if dist.get(0, 0) < 3:
        step_log.append("WARNING: Very few dropout samples — injecting 5 synthetic profiles to enable SMOTE.")
        synth = pd.DataFrame({
            'BM': [0, 0, 1, 0, 1], 'BI': [0, 1, 0, 0, 0],
            'Math': [0, 0, 0, 1, 0], 'Sejarah': [0, 0, 0, 0, 1],
            'Avg_STEM': [0.0, 0.5, 0.0, 1.0, 0.0], 'Avg_Art_Biz': [0.0, 0.0, 0.5, 0.0, 0.0],
            'Elective_Count': [0, 1, 0, 2, 0], 'Avg_Elective': [0.0, 0.5, 0.0, 1.0, 0.0]
        })
        synth_labels = pd.Series([0, 0, 0, 0, 0])
        X_train = pd.concat([X_train, synth], ignore_index=True)
        y_train = pd.concat([y_train, synth_labels], ignore_index=True)
        dist = Counter(y_train)

    if SMOTE_AVAILABLE:
        min_class_count = min(dist.values())
        k = min(5, min_class_count - 1)
        if k >= 1:
            try:
                smote = SMOTE(random_state=42, k_neighbors=k)
                X_res, y_res = smote.fit_resample(X_train, y_train)
                after_counts = normalize_class_counts(Counter(y_res))
                step_log.append(f"SMOTE balanced distribution: {dict(Counter(y_res))} [k_neighbors={k}]")
                return X_res, y_res, before_counts, after_counts
            except Exception as e:
                step_log.append(f"SMOTE failed ({e}), using original distribution.")
        else:
            step_log.append("Not enough samples for SMOTE, skipping.")
    else:
        step_log.append("imblearn not installed — SMOTE skipped.")
    return X_train, y_train, before_counts, before_counts


def train_decision_tree(X_train, y_train):
    from sklearn.tree import DecisionTreeClassifier
    model = DecisionTreeClassifier(
        criterion='gini', max_depth=8, min_samples_split=10,
        min_samples_leaf=4, class_weight='balanced',
        ccp_alpha=0.005, random_state=42
    )
    model.fit(X_train, y_train)
    return model, None

def train_random_forest(X_train, y_train, n_estimators=150):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=10, min_samples_split=8,
        min_samples_leaf=3, max_features='sqrt', bootstrap=True,
        oob_score=False, class_weight='balanced_subsample',
        n_jobs=SAFE_N_JOBS, random_state=42
    )
    model.fit(X_train, y_train)
    return model, None

def train_svm(X_train, y_train, enable_proba=True):
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = SVC(
        kernel='rbf', C=5.0, gamma='scale',
        probability=enable_proba, class_weight='balanced', random_state=42
    )
    model.fit(X_scaled, y_train)
    return model, scaler

def train_knn(X_train, y_train):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    k = int(np.sqrt(len(y_train)))
    if k % 2 == 0: k += 1
    k = max(3, min(15, k))
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = KNeighborsClassifier(
        n_neighbors=k, weights='distance',
        metric='minkowski', p=2, algorithm='ball_tree'
    )
    model.fit(X_scaled, y_train)
    return model, scaler

def get_feature_weights(model, model_code, X_test, y_test, scaler=None, step_log=None, n_repeats=5):
    if step_log is None: step_log = []
    weights = []
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        weights = [{"feature": f, "weight": round(float(w), 4)} for f, w in zip(FEATURES, importances)]
    else:
        try:
            from sklearn.inspection import permutation_importance
            X_eval = scaler.transform(X_test) if scaler is not None else X_test
            result = permutation_importance(model, X_eval, y_test, n_repeats=n_repeats, random_state=42, n_jobs=SAFE_N_JOBS)
            importances = result.importances_mean
            importances = np.clip(importances, 0, None)
            total = np.sum(importances)
            if total > 0: importances = importances / total
            weights = [{"feature": f, "weight": round(float(w), 4)} for f, w in zip(FEATURES, importances)]
        except Exception as e:
            w = round(1.0 / len(FEATURES), 4)
            weights = [{"feature": f, "weight": w} for f in FEATURES]
            
    return sorted(weights, key=lambda x: x['weight'], reverse=True)


def compute_eval_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    prec = round(float(precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100), 2)
    rec = round(float(recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100), 2)
    f1 = round(float(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100), 2)
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm
    }

def _run_training_sync(payload: TrainingData):
    step_log = []
    try:
        # Load and clean data
        df = pd.DataFrame(payload.data)
        if df.empty or len(df) < 10:
            return {
                "status": "error",
                "message": "Not enough valid training records (minimum 10 required)."
            }

        # Ensure numeric types
        for col in FEATURES + [TARGET]:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df.dropna(subset=FEATURES + [TARGET], inplace=True)
        df[TARGET] = df[TARGET].astype(int)
        df = df[df[TARGET] >= 0].copy()

        if len(df) < 10:
            return {
                "status": "error",
                "message": "Not enough clean numeric records after filtering (minimum 10 required)."
            }
        
        X = df[FEATURES]
        y = df[TARGET]
        
        student_ids = df['student_id'] if 'student_id' in df.columns else pd.Series(range(len(df)))

        unique_classes = y.unique()
        can_stratify = all(sum(y == c) >= 2 for c in unique_classes) and len(unique_classes) > 1
        stratify_arg = y if can_stratify else None

        trainers = {
            'dt': train_decision_tree,
            'rf': train_random_forest,
            'svm': train_svm,
            'knn': train_knn
        }

        all_grid_results = []

        if payload.model_code == 'auto':
            # Fast Scikit-Learn Grid Search across 4 models x 5 splits:
            # - Evaluates SVM with probability=False during grid scan (5x faster, identical decision boundary),
            #   then refits the winning SVM split once with probability=True for calibrated predict_proba.
            # - Computes permutation_importance only for the best split per non-tree model instead of all 10 runs.
            splits_to_test = [0.5, 0.4, 0.3, 0.2, 0.1]
            best_bundle = None
            best_acc = -1.0
            best_per_model = {}

            for ts in splits_to_test:
                X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
                    X, y, student_ids, test_size=ts, random_state=42, stratify=stratify_arg
                )
                X_tr_bal, y_tr_bal, b_cnt, a_cnt = balance_with_smote(X_tr, y_tr, step_log)

                for m_code, trainer_fn in trainers.items():
                    if m_code == 'svm':
                        cand_m, cand_sc = train_svm(X_tr_bal, y_tr_bal, enable_proba=False)
                    elif m_code == 'rf':
                        cand_m, cand_sc = train_random_forest(X_tr_bal, y_tr_bal, n_estimators=120)
                    else:
                        cand_m, cand_sc = trainer_fn(X_tr_bal, y_tr_bal)

                    cand_eval = cand_sc.transform(X_te) if cand_sc is not None else X_te
                    cand_pred = cand_m.predict(cand_eval)
                    cand_acc = round(float(accuracy_score(y_te, cand_pred) * 100), 2)
                    cand_metrics = compute_eval_metrics(y_te, cand_pred)
                    cand_weights = (
                        get_feature_weights(cand_m, m_code, X_te, y_te, scaler=cand_sc, step_log=step_log)
                        if hasattr(cand_m, 'feature_importances_')
                        else []
                    )

                    grid_entry = {
                        "model": m_code,
                        "test_size": float(ts),
                        "accuracy": cand_acc,
                        "training_rows": len(df),
                        "weights": cand_weights,
                        "metrics": cand_metrics
                    }
                    all_grid_results.append(grid_entry)

                    if m_code not in best_per_model or cand_acc > best_per_model[m_code]["acc"]:
                        best_per_model[m_code] = {
                            "model": cand_m,
                            "scaler": cand_sc,
                            "acc": cand_acc,
                            "test_size": float(ts),
                            "X_tr_bal": X_tr_bal,
                            "y_tr_bal": y_tr_bal,
                            "X_te": X_te,
                            "y_te": y_te,
                            "grid_entry": grid_entry,
                        }

                    if cand_acc > best_acc:
                        best_acc = cand_acc
                        best_bundle = {
                            "model": cand_m,
                            "scaler": cand_sc,
                            "model_code": m_code,
                            "test_size": float(ts),
                            "X_tr_bal": X_tr_bal,
                            "y_tr_bal": y_tr_bal,
                            "X_test": X_te,
                            "y_test": y_te,
                            "id_test": id_te,
                            "y_pred": cand_pred,
                            "acc": cand_acc,
                            "metrics": cand_metrics,
                            "weights": cand_weights,
                            "smote_before": b_cnt,
                            "smote_after": a_cnt
                        }

            # Refit winning SVM with probability=True once so saved model_svm.pkl supports predict_proba
            if 'svm' in best_per_model:
                svm_b = best_per_model['svm']
                svm_prob_m, svm_prob_sc = train_svm(svm_b["X_tr_bal"], svm_b["y_tr_bal"], enable_proba=True)
                svm_b["model"] = svm_prob_m
                svm_b["scaler"] = svm_prob_sc
                if best_bundle["model_code"] == 'svm':
                    best_bundle["model"] = svm_prob_m
                    best_bundle["scaler"] = svm_prob_sc

            # Compute permutation_importance once for the best SVM & KNN splits (and backfill sibling entries)
            for m_code in ('svm', 'knn'):
                if m_code in best_per_model:
                    mb = best_per_model[m_code]
                    w = get_feature_weights(
                        mb["model"], m_code, mb["X_te"], mb["y_te"],
                        scaler=mb["scaler"], step_log=step_log, n_repeats=3
                    )
                    mb["grid_entry"]["weights"] = w
                    for ge in all_grid_results:
                        if ge["model"] == m_code and not ge["weights"]:
                            ge["weights"] = w
                    if best_bundle["model_code"] == m_code:
                        best_bundle["weights"] = w

            model = best_bundle["model"]
            scaler = best_bundle["scaler"]
            chosen_model_code = best_bundle["model_code"]
            chosen_test_size = best_bundle["test_size"]
            X_test = best_bundle["X_test"]
            y_test = best_bundle["y_test"]
            id_test = best_bundle["id_test"]
            y_pred = best_bundle["y_pred"]
            acc = best_bundle["acc"]
            eval_metrics = best_bundle["metrics"]
            weights = best_bundle["weights"]
            before_counts = best_bundle["smote_before"]
            after_counts = best_bundle["smote_after"]
        elif payload.model_code in trainers:
            best_per_model = {}
            chosen_model_code = payload.model_code
            chosen_test_size = float(payload.test_size)
            X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
                X, y, student_ids, test_size=chosen_test_size, random_state=42, stratify=stratify_arg
            )
            X_train_bal, y_train_bal, before_counts, after_counts = balance_with_smote(X_train, y_train, step_log)
            model, scaler = trainers[chosen_model_code](X_train_bal, y_train_bal)
            X_test_eval = scaler.transform(X_test) if scaler is not None else X_test
            y_pred = model.predict(X_test_eval)
            acc = round(float(accuracy_score(y_test, y_pred) * 100), 2)
            eval_metrics = compute_eval_metrics(y_test, y_pred)
            weights = get_feature_weights(model, chosen_model_code, X_test, y_test, scaler=scaler, step_log=step_log)
        else:
            raise HTTPException(status_code=400, detail="Invalid model code")

        # Save model artifacts (in Auto-Pilot, refresh best .pkl for all 4 algorithms on the current dataset)
        saved_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved')
        os.makedirs(saved_dir, exist_ok=True)
        for m_code, m_bundle in best_per_model.items():
            joblib.dump(m_bundle["model"], os.path.join(saved_dir, f'model_{m_code}.pkl'))
            if m_bundle["scaler"] is not None:
                joblib.dump(m_bundle["scaler"], os.path.join(saved_dir, f'scaler_{m_code}.pkl'))
        joblib.dump(model, os.path.join(saved_dir, f'model_{chosen_model_code}.pkl'))
        if scaler is not None:
            joblib.dump(scaler, os.path.join(saved_dir, f'scaler_{chosen_model_code}.pkl'))

        # Prepare sample predictions
        sample_size = len(X_test)
        X_test_arr = X_test.values[:sample_size]
        y_test_arr = y_test.values[:sample_size]
        y_pred_arr = y_pred[:sample_size]
        id_test_arr = id_test.values[:sample_size]
        
        X_test_display = scaler.transform(X_test_arr) if scaler is not None else X_test_arr

        if hasattr(model, 'predict_proba'):
            probs_matrix = model.predict_proba(X_test_display)
            max_probs = np.max(probs_matrix, axis=1) * 100
        else:
            max_probs = np.full(sample_size, 100.0)

        predictions_sample = []
        for i in range(sample_size):
            predictions_sample.append({
                "student_id": str(id_test_arr[i]),
                "index": int(i + 1),
                "actual": TARGET_MAP.get(int(y_test_arr[i]), "Unknown"),
                "predicted": TARGET_MAP.get(int(y_pred_arr[i]), "Unknown"),
                "correct": bool(y_test_arr[i] == y_pred_arr[i]),
                "confidence": round(float(max_probs[i]), 1)
            })

        # Refresh ML program suitability classifier when training rows carry program_code
        if 'program_code' in df.columns:
            try:
                prog_df = df[df[TARGET] >= 2].copy()
                if len(prog_df) < 50:
                    prog_df = df[df[TARGET] >= 1].copy()
                prog_df['program'] = prog_df['program_code']
                prog_art = train_program_model_from_df(prog_df)
                step_log.append(f"Program suitability ML model updated ({prog_art['sample_count']} alumni records).")
            except Exception as pe:
                step_log.append(f"Program suitability ML update skipped: {pe}")

        return {
            "status": "success",
            "model": chosen_model_code,
            "accuracy": acc,
            "training_records": len(df),
            "test_size": chosen_test_size,
            "weights": weights,
            "metrics": eval_metrics,
            "smote_before": before_counts,
            "smote_after": after_counts,
            "predictions_sample": predictions_sample,
            "all_results": all_grid_results,
            "source": "scikit_learn",
            "log": step_log
        }
    except Exception as e:
        import traceback
        return {
            "status": "error",
            "message": str(e),
            "trace": traceback.format_exc()
        }


@app.post("/train")
async def train_endpoint(payload: TrainingData):
    return await asyncio.to_thread(_run_training_sync, payload)


class PredictData(BaseModel):
    model_code: str
    features: List[float]


def _run_predict_sync(payload: PredictData):
    try:
        if len(payload.features) != len(FEATURES):
            return {"status": "error", "message": f"Expected {len(FEATURES)} features, got {len(payload.features)}."}

        model_path = os.path.join(os.path.dirname(__file__), 'saved', f'model_{payload.model_code}.pkl')
        scaler_path = os.path.join(os.path.dirname(__file__), 'saved', f'scaler_{payload.model_code}.pkl')
        
        if not os.path.exists(model_path):
            raise HTTPException(status_code=400, detail="Model not trained yet.")
            
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
        
        X_input = np.array([payload.features])
        X_scaled = scaler.transform(X_input) if scaler else X_input
            
        probs = model.predict_proba(X_scaled)[0]
        classes = model.classes_
        
        prob_dict = {TARGET_MAP[c]: round(float(p)*100, 1) for c, p in zip(classes, probs)}
        survival = round(100.0 - prob_dict.get('Dropped Out / Failed', 0.0), 1)
        
        # Determine predicted class (highest probability class)
        pred_class_idx = int(np.argmax(probs))
        pred_class = int(classes[pred_class_idx])
        pred_label = TARGET_MAP.get(pred_class, 'Unknown')
        
        fc = []
        if hasattr(model, 'feature_importances_'):
            imps = model.feature_importances_
            for i, f in enumerate(FEATURES):
                fc.append({"feature": f, "importance": round(float(imps[i]), 4), "value": payload.features[i], "impact": round(float(imps[i]) * payload.features[i], 4)})
        else:
            w = 1.0 / len(FEATURES)
            for i, f in enumerate(FEATURES):
                fc.append({"feature": f, "importance": round(w, 4), "value": payload.features[i], "impact": round(w * payload.features[i], 4)})
                
        # Sort feature contributions by importance descending
        fc = sorted(fc, key=lambda x: x['importance'], reverse=True)

        prog_res = compute_program_suitability(payload.features, survival)

        response_obj = {
            "status": "success",
            "prediction": pred_class,
            "label": pred_label,
            "survival_probability": survival,
            "probabilities": prob_dict,
            "feature_contributions": fc
        }
        if prog_res:
            response_obj["recommended_program"] = prog_res["recommended_program"]
            response_obj["program_suitability"] = prog_res["program_suitability"]
            response_obj["program_ml_probs"] = prog_res["program_ml_probs"]
        return response_obj
    except Exception as e:
        import traceback
        return {"status": "error", "message": str(e), "trace": traceback.format_exc()}


@app.post("/predict")
async def predict_endpoint(payload: PredictData):
    return await asyncio.to_thread(_run_predict_sync, payload)


@app.get("/inspect/{model_code}")
async def inspect_model_endpoint(model_code: str, tree_index: int = 0):
    def _inspect():
        from inspect_model import inspect_saved_model
        return inspect_saved_model(model_code, tree_index)
    try:
        return await asyncio.to_thread(_inspect)
    except Exception as e:
        import traceback
        return {"status": "error", "message": str(e), "trace": traceback.format_exc()}


def parse_spm_grades(text: str) -> Dict[str, str]:
    grades_map = {}
    
    # Map of possible OCR strings (lowercase) to standard System Subject Names
    subject_aliases = {
        "bahasa melayu": "Bahasa Melayu",
        "bahasa inggeris": "Bahasa Inggeris",
        "english": "Bahasa Inggeris",
        "mathematics": "Mathematics",
        "matematik": "Mathematics",
        "sejarah": "Sejarah",
        "physics": "Physics",
        "fizik": "Physics",
        "chemistry": "Chemistry",
        "kimia": "Chemistry",
        "biology": "Biology",
        "biologi": "Biology",
        "additional mathematics": "Additional Mathematics",
        "matematik tambahan": "Additional Mathematics",
        "computer science": "Computer Science",
        "sains komputer": "Computer Science",
        "asas sains komputer": "Computer Science",
        "information technology": "Information Technology",
        "teknologi maklumat": "Information Technology",
        "graphic communication technical": "Graphic Communication Technical",
        "grafik komunikasi teknikal": "Graphic Communication Technical",
        "lukisan kejuruteraan": "Graphic Communication Technical",
        "invention": "Invention",
        "reka cipta": "Invention",
        "agriculture": "Agriculture",
        "pertanian": "Agriculture",
        "civil engineering studies": "Civil Engineering Studies",
        "pengajian kejuruteraan awam": "Civil Engineering Studies",
        "mechanical engineering studies": "Mechanical Engineering Studies",
        "pengajian kejuruteraan mekanikal": "Mechanical Engineering Studies",
        "electrical engineering studies": "Electrical Engineering Studies",
        "pengajian kejuruteraan elektrik": "Electrical Engineering Studies",
        "asas kelestarian": "Asas Kelestarian",
        "home science": "Home Science",
        "sains rumah tangga": "Home Science",
        "ekonomi rumah tangga": "Home Science",
        "english for science and technology": "English for Science and Technology",
        "additional science": "Additional Science",
        "sains tambahan": "Additional Science",
        "prinsip perakaunan": "Prinsip Perakaunan",
        "ekonomi asas": "Ekonomi",
        "ekonomi": "Ekonomi",
        "perniagaan": "Perniagaan",
        "perdagangan": "Perniagaan",
        "pengajian keusahawanan": "Pengajian Keusahawanan",
        "pendidikan islam": "Pendidikan Islam",
        "pendidikan agama islam": "Pendidikan Islam",
        "science": "Science",
        "sains": "Science",
        "sains sukan": "Sains Sukan",
        "pengetahuan sains sukan": "Sains Sukan",
        "pendidikan moral": "Pendidikan Moral",
        "geografi": "Geografi",
        "tasawwur islam": "Tasawwur Islam",
        "tasawur islam": "Tasawwur Islam",
        "pendidikan seni visual": "Pendidikan Seni Visual",
        "pendidikan muzik": "Pendidikan Muzik",
        "bahasa arab tinggi": "Bahasa Arab",
        "bahasa arab komunikasi": "Bahasa Arab",
        "bahasa arab": "Bahasa Arab",
        "bahasa cina": "Bahasa Cina",
        "bahasa tamil": "Bahasa Tamil",
        "bahasa iban": "Bahasa Iban",
        "bahasa kadazandusun": "Bahasa Kadazandusun",
        "bahasa semai": "Bahasa Semai",
        "bahasa punjabi": "Bahasa Punjabi",
        "bahasa perancis": "Bahasa Perancis",
        "bahasa jepun": "Bahasa Jepun",
        "bahasa jerman": "Bahasa Jerman",
        "bahasa korea": "Bahasa Korea",
        "pendidikan al-quran dan al-sunnah": "Pendidikan Al-Quran dan Al-Sunnah",
        "pendidikan al-quran dan as-sunnah": "Pendidikan Al-Quran dan Al-Sunnah",
        "pendidikan al-quran": "Pendidikan Al-Quran dan Al-Sunnah",
        "pendidikan syariah islamiah": "Pendidikan Syariah Islamiah",
        "pendidikan syariah": "Pendidikan Syariah Islamiah",
        "usul al-din": "Usul Al-Din",
        "al-syariah": "Al-Syariah",
        "al-lughah al-arabiah": "Al-Lughah Al-Arabiah Al-Muasirah",
        "manahij al-ulum": "Manahij Al-Ulum Al-Islamiah",
        "al-adab wa al-balaghah": "Al-Adab Wa Al-Balaghah",
        "hifz al-quran": "Hifz Al-Quran",
        "maharat al-quran": "Maharat Al-Quran",
        "turath al-quran": "Turath Al-Quran dan Al-Sunnah",
        "turath dirasat": "Turath Dirasat Islamiah",
        "turath bahasa arab": "Turath Bahasa Arab",
        "bible knowledge": "Bible Knowledge",
        "pengetahuan bible": "Bible Knowledge",
        "seni halus": "Seni Halus",
        "reka bentuk": "Reka Bentuk",
        "tari": "Tari",
        "teater": "Teater",
        "pengajian agroteknologi": "Pengajian Agroteknologi",
        "pembinaan domestik": "Pembinaan Domestik",
        "membuat perabot": "Membuat Perabot",
        "kerja paip domestik": "Kerja Paip Domestik",
        "pendawaian domestik": "Pendawaian Domestik",
        "kimpalan arka dan gas": "Kimpalan Arka dan Gas",
        "menservis automobil": "Menservis Automobil",
        "menservis motosikal": "Menservis Motosikal",
        "menservis peralatan penyejukan": "Menservis Peralatan Penyejukan dan Penyamanan Udara",
        "menservis peralatan elektrik": "Menservis Peralatan Elektrik Domestik",
        "rekaan dan jahitan pakaian": "Rekaan dan Jahitan Pakaian",
        "katering dan penyajian": "Katering dan Penyajian",
        "pemprosesan makanan": "Pemprosesan Makanan",
        "penjagaan muka": "Penjagaan Muka dan Penggayaan Rambut",
        "asuhan dan pendidikan awal": "Asuhan dan Pendidikan Awal Kanak-Kanak",
        "gerontologi asas": "Gerontologi Asas dan Geriatrik",
        "landskap dan nurseri": "Landskap dan Nurseri",
        "akuakultur": "Akuakultur dan Haiwan Rekreasi",
        "tanaman makanan": "Tanaman Makanan",
        "produksi reka tanda": "Produksi Reka Tanda",
        "seni reka tanda": "Produksi Reka Tanda",
        "hiasan dalaman": "Hiasan Dalaman",
        "produksi multimedia": "Produksi Multimedia",
        "grafik berkomputer": "Grafik Berkomputer Digital",
        "literature in english": "Literature in English",
        "kesusasteraan bahasa inggeris": "Literature in English",
        "kesusasteraan melayu komunikatif": "Kesusasteraan Melayu",
        "kesusasteraan melayu": "Kesusasteraan Melayu",
        "kesusasteraan cina": "Kesusasteraan Cina",
        "kesusasteraan tamil": "Kesusasteraan Tamil"
    }
    
    lines = text.split('\n')
    for line in lines:
        line_lower = line.lower()
        for alias, std_name in subject_aliases.items():
            if alias in line_lower:
                # Try to extract grade
                # We look for standard SPM grades: A+, A, A-, B+, B, C+, C, D, E, G
                # Using negative lookbehind/lookahead to avoid matching inside words
                match = re.search(r'(?<![a-zA-Z])(A\+|A-|A|B\+|B|C\+|C|D|E|G)(?![a-zA-Z])', line, re.IGNORECASE)
                if match:
                    # Prevent overwriting if we already matched this standard subject with a different alias
                    if std_name not in grades_map:
                        grades_map[std_name] = match.group(1).upper()
                    break # Move to next line once a subject is found in this line
                    
    return grades_map

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    try:
        content = await file.read()
        filename = file.filename.lower()
        text = ""

        # Check if PDF
        if filename.endswith(".pdf"):
            if fitz is None:
                return {"status": "error", "message": "PyMuPDF (fitz) is not installed on the server."}
            try:
                # Try extracting digital text
                pdf_document = fitz.open(stream=content, filetype="pdf")
                for page_num in range(len(pdf_document)):
                    page = pdf_document.load_page(page_num)
                    text += page.get_text()
                
                # If very little text, might be scanned PDF, fallback to image (Skipping for now due to Tesseract dependency)
            except Exception as pdf_e:
                print(f"PyMuPDF error: {pdf_e}")
                pass
        
        # If image or text wasn't extracted well
        if not text.strip():
            try:
                if filename.endswith(('.png', '.jpg', '.jpeg')):
                    if Image is None or pytesseract is None:
                        return {"status": "error", "message": "Pillow / pytesseract is not installed on the server."}
                    img = Image.open(io.BytesIO(content))
                    text = pytesseract.image_to_string(img)
            except Exception as img_e:
                # Give a specific error if tesseract is missing
                if "tesseract is not installed" in str(img_e).lower() or "tesseract" in str(img_e).lower():
                    return {"status": "error", "message": "Tesseract-OCR is required for images but is not installed on the server. Please install Tesseract-OCR."}
                else:
                    return {"status": "error", "message": f"Image OCR failed: {img_e}"}
        
        if not text.strip():
             return {"status": "error", "message": "Could not extract text from the provided file."}

        grades = parse_spm_grades(text)
        
        # If we successfully parsed text but no grades were found, tell the user
        if not grades:
             return {"status": "error", "message": "Text was extracted, but no recognized SPM subjects or grades were found."}
        
        return {
            "status": "success",
            "extracted_text": text,
            "parsed_grades": grades
        }
        
    except Exception as e:
        import traceback
        return {"status": "error", "message": str(e), "trace": traceback.format_exc()}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
