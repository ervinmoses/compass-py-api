import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES = [
    'BM', 'BI', 'Math', 'Sejarah',
    'Avg_STEM', 'Avg_Art_Biz', 'Elective_Count', 'Avg_Elective'
]

PROGRAMS = [
    'Software Engineering',
    'Data Science',
    'Network Engineering',
    'Multimedia Technology',
    'Business Computing',
]

GRADE_MERIT = {
    'A+': 18, 'A': 16, 'A-': 14,
    'B+': 12, 'B': 10,
    'C+': 8, 'C': 6,
    'D': 4, 'E': 2,
    'G': 0, 'F': 0, 'TT': 0,
}
MERIT_NORM = 4.5

ALIASES = {
    'BAHASA INGGERIS (ENGLISH)': 'BAHASA INGGERIS',
    'ENGLISH': 'BAHASA INGGERIS',
    'MATEMATIK': 'MATHEMATICS',
    'HISTORY': 'SEJARAH',
    'MATEMATIK TAMBAHAN': 'ADDITIONAL MATHEMATICS',
    'ADD MATH': 'ADDITIONAL MATHEMATICS',
    'FIZIK': 'PHYSICS',
    'KIMIA': 'CHEMISTRY',
    'BIOLOGI': 'BIOLOGY',
    'SAINS': 'SCIENCE',
    'SAINS TAMBAHAN': 'ADDITIONAL SCIENCE',
    'SAINS KOMPUTER': 'COMPUTER SCIENCE',
    'TEKNOLOGI MAKLUMAT': 'INFORMATION TECHNOLOGY',
    'GRAFIK KOMUNIKASI TEKNIKAL': 'GRAPHIC COMMUNICATION TECHNICAL',
    'LUKISAN KEJURUTERAAN': 'GRAPHIC COMMUNICATION TECHNICAL',
    'REKA CIPTA': 'INVENTION',
    'PERTANIAN': 'AGRICULTURE',
    'PENGAJIAN KEJURUTERAAN AWAM': 'CIVIL ENGINEERING STUDIES',
    'PENGAJIAN KEJURUTERAAN MEKANIKAL': 'MECHANICAL ENGINEERING STUDIES',
    'PENGAJIAN KEJURUTERAAN ELEKTRIK': 'ELECTRICAL ENGINEERING STUDIES',
    'SAINS RUMAH TANGGA': 'HOME SCIENCE',
    'EKONOMI RUMAH TANGGA': 'HOME SCIENCE',
    'EST': 'ENGLISH FOR SCIENCE AND TECHNOLOGY',
    'SAINS PERTANIAN': 'AGRICULTURE',
    'PENDIDIKAN AGAMA ISLAM': 'PENDIDIKAN ISLAM',
    'PENGETAHUAN SAINS SUKAN': 'SAINS SUKAN',
    'KESUSASTERAAN BAHASA INGGERIS': 'LITERATURE IN ENGLISH',
    'KESUSASTERAAN MELAYU KOMUNIKATIF': 'KESUSASTERAAN MELAYU',
    'PENDIDIKAN AL-QURAN DAN AS-SUNNAH': 'PENDIDIKAN AL-QURAN DAN AL-SUNNAH',
    'TASAWUR ISLAM': 'TASAWWUR ISLAM',
    'BAHASA ARAB TINGGI': 'BAHASA ARAB',
    'BAHASA ARAB KOMUNIKASI': 'BAHASA ARAB',
    'PENGETAHUAN BIBLE': 'BIBLE KNOWLEDGE',
    'GRAFIK BERKOMPUTER': 'GRAFIK BERKOMPUTER DIGITAL',
    'SENI REKA TANDA': 'PRODUKSI REKA TANDA',
    'PENJAGAAN MUKA DAN DANDANAN RAMBUT': 'PENJAGAAN MUKA DAN PENGGAYAAN RAMBUT',
    'GERONTOLOGI ASAS DAN PERKHIDMATAN GERIATRIK': 'GERONTOLOGI ASAS DAN GERIATRIK',
}

MANDATORY = {'BAHASA MELAYU', 'BAHASA INGGERIS', 'MATHEMATICS', 'SEJARAH'}
STEM_SUBJECTS = {
    'MATHEMATICS', 'ADDITIONAL MATHEMATICS', 'BIOLOGY', 'CHEMISTRY', 'PHYSICS',
    'SCIENCE', 'ADDITIONAL SCIENCE', 'INFORMATION AND COMMUNICATION TECHNOLOGY',
    'BASICS OF COMPUTER SCIENCE', 'DESIGN AND TECHNOLOGY', 'GRAPHICS COMMUNICATION',
    'ASAS SAINS KOMPUTER', 'REKA BENTUK DAN TEKNOLOGI', 'COMPUTER SCIENCE',
    'INFORMATION TECHNOLOGY', 'GRAPHIC COMMUNICATION TECHNICAL', 'INVENTION',
    'AGRICULTURE', 'PENGAJIAN AGROTEKNOLOGI',
    'CIVIL ENGINEERING STUDIES', 'MECHANICAL ENGINEERING STUDIES',
    'ELECTRICAL ENGINEERING STUDIES', 'HOME SCIENCE', 'ASAS KELESTARIAN',
    'ENGLISH FOR SCIENCE AND TECHNOLOGY',
    'PEMBINAAN DOMESTIK', 'MEMBUAT PERABOT', 'KERJA PAIP DOMESTIK', 'PENDAWAIAN DOMESTIK',
    'KIMPALAN ARKA DAN GAS', 'MENSERVIS AUTOMOBIL', 'MENSERVIS MOTOSIKAL',
    'MENSERVIS PERALATAN PENYEJUKAN DAN PENYAMANAN UDARA', 'MENSERVIS PERALATAN ELEKTRIK DOMESTIK',
    'REKAAN DAN JAHITAN PAKAIAN', 'KATERING DAN PENYAJIAN', 'PEMPROSESAN MAKANAN',
    'PENJAGAAN MUKA DAN PENGGAYAAN RAMBUT', 'ASUHAN DAN PENDIDIKAN AWAL KANAK-KANAK',
    'GERONTOLOGI ASAS DAN GERIATRIK', 'LANDSKAP DAN NURSERI',
    'AKUAKULTUR DAN HAIWAN REKREASI', 'TANAMAN MAKANAN',
    'PRODUKSI REKA TANDA', 'HIASAN DALAMAN', 'PRODUKSI MULTIMEDIA', 'GRAFIK BERKOMPUTER DIGITAL',
}
ART_BIZ_SUBJECTS = {
    'BAHASA MELAYU', 'BAHASA INGGERIS', 'SEJARAH', 'PENDIDIKAN ISLAM', 'PENDIDIKAN MORAL',
    'PRINSIP PERAKAUNAN', 'PERDAGANGAN', 'EKONOMI ASAS', 'EKONOMI', 'PERNIAGAAN', 'PENGAJIAN KEUSAHAWANAN',
    'GEOGRAFI', 'PENDIDIKAN SENI VISUAL', 'PENDIDIKAN MUZIK', 'SENI HALUS', 'REKA BENTUK', 'TARI', 'TEATER',
    'PENDIDIKAN JASMANI DAN PENDIDIKAN KESIHATAN', 'SAINS SUKAN', 'BIBLE KNOWLEDGE',
    'KESUSASTERAAN MELAYU', 'LITERATURE IN ENGLISH', 'KESUSASTERAAN CINA', 'KESUSASTERAAN TAMIL',
    'PENDIDIKAN AL-QURAN DAN AL-SUNNAH', 'PENDIDIKAN SYARIAH ISLAMIAH', 'TASAWWUR ISLAM',
    'USUL AL-DIN', 'AL-SYARIAH', 'AL-LUGHAH AL-ARABIAH AL-MUASIRAH', "AL-LUGHAH AL-'ARABIAH AL-MU'ASIRAH",
    'MANAHIJ AL-ULUM AL-ISLAMIAH', "MANAHIJ AL-'ULUM AL-ISLAMIAH", 'AL-ADAB WA AL-BALAGHAH',
    'HIFZ AL-QURAN', 'MAHARAT AL-QURAN', 'TURATH AL-QURAN DAN AL-SUNNAH',
    'TURATH DIRASAT ISLAMIAH', 'TURATH BAHASA ARAB',
    'BAHASA ARAB', 'BAHASA CINA', 'BAHASA TAMIL', 'BAHASA IBAN', 'BAHASA KADAZANDUSUN',
    'BAHASA SEMAI', 'BAHASA PUNJABI', 'BAHASA PERANCIS', 'BAHASA JEPUN', 'BAHASA JERMAN', 'BAHASA KOREA',
}

PROG_MAP = {
    'HC00': 'Software Engineering', 'UH6481001': 'Software Engineering', 'SOFTWARE ENGINEERING': 'Software Engineering',
    'HC05': 'Network Engineering', 'UH6481002': 'Network Engineering', 'NETWORK ENGINEERING': 'Network Engineering',
    'HC12': 'Multimedia Technology', 'UH6481003': 'Multimedia Technology', 'MULTIMEDIA TECHNOLOGY': 'Multimedia Technology',
    'HC13': 'Business Computing', 'UH6481004': 'Business Computing', 'BUSINESS COMPUTING': 'Business Computing',
    'HC14': 'Data Science', 'UH6481005': 'Data Science', 'DATA SCIENCE': 'Data Science',
}


def saved_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved')


def train_program_model_from_df(df: pd.DataFrame) -> dict:
    df_clean = df.copy()
    df_clean['program'] = df_clean['program'].astype(str).str.strip().str.upper().map(
        lambda v: PROG_MAP.get(v, None)
    )
    df_clean = df_clean.dropna(subset=['program'])
    for col in FEATURES:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    df_clean = df_clean.dropna(subset=FEATURES)

    if len(df_clean) < 25 or df_clean['program'].nunique() < 5:
        raise ValueError("Insufficient program data across all 5 programs to train model_program.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[FEATURES].values)
    y = df_clean['program'].values

    clf = LogisticRegression(
        class_weight='balanced',
        C=0.8,
        max_iter=1000,
        random_state=42,
    )
    clf.fit(X_scaled, y)

    out_dir = saved_dir()
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(out_dir, 'model_program.pkl'))
    joblib.dump(scaler, os.path.join(out_dir, 'scaler_program.pkl'))

    artifact = {
        'model_type': 'LogisticRegression_Balanced_Multinomial',
        'features': FEATURES,
        'classes': [str(c) for c in clf.classes_],
        'scaler_mean': [round(float(v), 8) for v in scaler.mean_],
        'scaler_scale': [round(float(v), 8) for v in scaler.scale_],
        'coef': [[round(float(w), 8) for w in row] for row in clf.coef_],
        'intercept': [round(float(b), 8) for b in clf.intercept_],
        'sample_count': int(len(df_clean)),
    }
    with open(os.path.join(out_dir, 'program_ml_model.json'), 'w', encoding='utf-8') as f:
        json.dump(artifact, f, indent=2)

    return artifact


def train_from_excel(excel_path: str = None) -> dict:
    import openpyxl
    if excel_path is None:
        excel_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset_2018-2022.xlsx')

    wb = openpyxl.load_workbook(excel_path, read_only=True)
    ws = wb.active
    next(ws.iter_rows(min_row=1, max_row=1))

    students = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        sid = str(r[0] or '').strip()
        if not sid:
            continue
        prog = PROG_MAP.get(str(r[2] or '').strip().upper())
        if not prog:
            continue
        if sid not in students:
            gpas = []
            for idx in range(4, 21):
                val = r[idx]
                if val is not None and str(val).strip() not in ('', '-', 'None'):
                    try:
                        gpas.append(float(val))
                    except Exception:
                        pass
            students[sid] = {'program': prog, 'spm': [], 'gpas': gpas}
        s_raw = str(r[21] or '').strip()
        g_raw = str(r[22] or '').strip()
        if s_raw and g_raw:
            students[sid]['spm'].append((s_raw, g_raw))

    rows = []
    for sid, info in students.items():
        bm = bi = math = sej = None
        stem_g, art_g, elec_g = [], [], []
        for s_raw, g_raw in info['spm']:
            s_norm = ALIASES.get(s_raw.strip().upper(), s_raw.strip().upper())
            g_part = g_raw.strip().split('/')[0].strip().upper()
            if g_part not in GRADE_MERIT:
                continue
            m4 = round(GRADE_MERIT[g_part] / MERIT_NORM, 2)
            if s_norm == 'BAHASA MELAYU':
                bm = max(bm or 0, m4)
            elif s_norm == 'BAHASA INGGERIS':
                bi = max(bi or 0, m4)
            elif s_norm == 'MATHEMATICS':
                math = max(math or 0, m4)
            elif s_norm == 'SEJARAH':
                sej = max(sej or 0, m4)
            if s_norm in STEM_SUBJECTS:
                stem_g.append(m4)
            if s_norm in ART_BIZ_SUBJECTS:
                art_g.append(m4)
            if s_norm not in MANDATORY:
                elec_g.append(m4)
        if None in (bm, bi, math, sej):
            continue

        avg_gpa = (sum(info['gpas']) / len(info['gpas'])) if info['gpas'] else 0.0
        sem_cnt = len(info['gpas'])
        # Filter to successful alumni who completed at least 6 semesters with CGPA >= 2.8
        if avg_gpa < 2.8 or sem_cnt < 6:
            continue

        rows.append({
            'program': info['program'],
            'BM': bm,
            'BI': bi,
            'Math': math,
            'Sejarah': sej,
            'Avg_STEM': round(sum(stem_g) / len(stem_g), 2) if stem_g else 0.0,
            'Avg_Art_Biz': round(sum(art_g) / len(art_g), 2) if art_g else 0.0,
            'Elective_Count': len(elec_g),
            'Avg_Elective': round(sum(elec_g) / len(elec_g), 2) if elec_g else 0.0,
        })

    return train_program_model_from_df(pd.DataFrame(rows))


def compute_program_suitability(features: list, survival_probability: float) -> dict:
    """Predict deterministic 5-program suitability using the trained Scikit-Learn program classifier."""
    out_dir = saved_dir()
    model_path = os.path.join(out_dir, 'model_program.pkl')
    scaler_path = os.path.join(out_dir, 'scaler_program.pkl')
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return {}

    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    X_in = np.array([features], dtype=float)
    X_sc = scaler.transform(X_in)
    probs = clf.predict_proba(X_sc)[0]
    classes = [str(c) for c in clf.classes_]

    surv = float(survival_probability)
    max_p = max(float(p) for p in probs) or 0.2

    items = []
    ml_probs = {}
    for cls_name, prob in zip(classes, probs):
        p = float(prob)
        ml_probs[cls_name] = round(p * 100.0, 2)
        raw_score = surv * (0.76 + 0.25 * (p / max_p)) + (p - 0.20) * 28.0
        pct = int(round(min(98.0, max(12.0, raw_score))))
        items.append({
            'program': cls_name,
            'percentage': pct,
            'ml_probability': round(p * 100.0, 2),
            '_raw': raw_score,
        })

    items.sort(key=lambda item: (-item['_raw'], -item['ml_probability'], item['program']))
    for item in items:
        item.pop('_raw', None)

    return {
        'recommended_program': items[0]['program'] if items else 'Software Engineering',
        'program_suitability': items,
        'program_ml_probs': ml_probs,
    }


if __name__ == '__main__':
    art = train_from_excel()
    print(f"Trained program ML model on {art['sample_count']} successful alumni across {len(art['classes'])} programs.")
