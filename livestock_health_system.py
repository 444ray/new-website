"""
AI-Based Livestock Health Monitoring System
Accra Technical University - HND Computer Science Project 2026
Authors: Raymond Tetteh, Wudu Desmond Mawuveve, Seth Owusu Yeboah
Supervisor: Mr. Gare Lawson

System Components:
    1. Data Preprocessing Module
    2. Random Forest Classifier (Disease Prediction)
    3. Rule-Based Engine (Expert Decision Support)
    4. Alert & Recommendation System
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# 1. SYNTHETIC DATASET GENERATOR
#    (Simulates farm data from D.I.S Farms, Nyamekye Farms, MaxMab Farms)
# =============================================================================

def generate_livestock_dataset(n_samples=1200, random_state=42):
    """
    Generates a realistic synthetic dataset for livestock health monitoring.
    Features are based on common veterinary health indicators for species
    found in the Accra Metropolitan Area farms.

    Species: Goat, Cattle, Poultry, Guinea Fowl, Pig, Rabbit
    Diseases monitored:
        - Foot-and-Mouth Disease (Cattle, Goat, Pig)
        - Newcastle Disease (Poultry, Guinea Fowl)
        - African Swine Fever (Pig)
        - Pasteurellosis (Rabbit, Goat)
        - Healthy (No disease)
    """
    np.random.seed(random_state)

    SPECIES = ['Goat', 'Cattle', 'Poultry', 'Guinea_Fowl', 'Pig', 'Rabbit']
    FARMS   = ['DIS_Farms', 'Nyamekye_Farms', 'MaxMab_Farms']

    records = []
    n_per_sample = n_samples // len(SPECIES)

    for species in SPECIES:
        for _ in range(n_per_sample):

            # ── Base physiological ranges by species ──────────────────────
            if species == 'Cattle':
                temp_healthy   = np.random.normal(38.5, 0.3)
                weight         = np.random.normal(300, 50)
                heart_rate_h   = np.random.normal(60, 5)
                resp_rate_h    = np.random.normal(26, 3)
            elif species == 'Goat':
                temp_healthy   = np.random.normal(39.0, 0.3)
                weight         = np.random.normal(40, 8)
                heart_rate_h   = np.random.normal(80, 8)
                resp_rate_h    = np.random.normal(20, 3)
            elif species in ('Poultry', 'Guinea_Fowl'):
                temp_healthy   = np.random.normal(41.5, 0.4)
                weight         = np.random.normal(2.0, 0.4)
                heart_rate_h   = np.random.normal(280, 20)
                resp_rate_h    = np.random.normal(30, 4)
            elif species == 'Pig':
                temp_healthy   = np.random.normal(39.0, 0.3)
                weight         = np.random.normal(80, 15)
                heart_rate_h   = np.random.normal(75, 8)
                resp_rate_h    = np.random.normal(20, 3)
            else:  # Rabbit
                temp_healthy   = np.random.normal(38.8, 0.3)
                weight         = np.random.normal(2.5, 0.4)
                heart_rate_h   = np.random.normal(220, 20)
                resp_rate_h    = np.random.normal(55, 5)

            # ── Assign health status & adjust vitals ──────────────────────
            rand = np.random.rand()

            if rand < 0.45:
                # HEALTHY
                health_status    = 'Healthy'
                temperature      = temp_healthy
                heart_rate       = heart_rate_h
                respiratory_rate = resp_rate_h
                feeding_score    = np.random.uniform(0.7, 1.0)   # 1 = normal
                movement_score   = np.random.uniform(0.7, 1.0)
                lethargy         = 0
                nasal_discharge  = 0
                skin_lesions     = 0
                diarrhea         = 0
                lameness         = 0

            elif rand < 0.65 and species in ('Cattle', 'Goat', 'Pig'):
                # FOOT-AND-MOUTH DISEASE
                health_status    = 'Foot_and_Mouth_Disease'
                temperature      = temp_healthy + np.random.uniform(1.5, 3.0)
                heart_rate       = heart_rate_h + np.random.uniform(10, 20)
                respiratory_rate = resp_rate_h + np.random.uniform(5, 10)
                feeding_score    = np.random.uniform(0.1, 0.4)
                movement_score   = np.random.uniform(0.1, 0.4)
                lethargy         = 1
                nasal_discharge  = 1
                skin_lesions     = 1
                diarrhea         = np.random.choice([0, 1], p=[0.4, 0.6])
                lameness         = 1

            elif rand < 0.65 and species in ('Poultry', 'Guinea_Fowl'):
                # NEWCASTLE DISEASE
                health_status    = 'Newcastle_Disease'
                temperature      = temp_healthy + np.random.uniform(1.0, 2.5)
                heart_rate       = heart_rate_h + np.random.uniform(20, 50)
                respiratory_rate = resp_rate_h + np.random.uniform(8, 15)
                feeding_score    = np.random.uniform(0.05, 0.3)
                movement_score   = np.random.uniform(0.05, 0.3)
                lethargy         = 1
                nasal_discharge  = 1
                skin_lesions     = 0
                diarrhea         = np.random.choice([0, 1], p=[0.3, 0.7])
                lameness         = np.random.choice([0, 1], p=[0.5, 0.5])

            elif rand < 0.65 and species == 'Rabbit':
                # PASTEURELLOSIS
                health_status    = 'Pasteurellosis'
                temperature      = temp_healthy + np.random.uniform(1.0, 2.0)
                heart_rate       = heart_rate_h + np.random.uniform(15, 30)
                respiratory_rate = resp_rate_h + np.random.uniform(10, 20)
                feeding_score    = np.random.uniform(0.1, 0.4)
                movement_score   = np.random.uniform(0.2, 0.5)
                lethargy         = 1
                nasal_discharge  = 1
                skin_lesions     = 0
                diarrhea         = 0
                lameness         = 0

            elif rand < 0.80 and species == 'Pig':
                # AFRICAN SWINE FEVER
                health_status    = 'African_Swine_Fever'
                temperature      = temp_healthy + np.random.uniform(2.0, 4.0)
                heart_rate       = heart_rate_h + np.random.uniform(15, 30)
                respiratory_rate = resp_rate_h + np.random.uniform(5, 12)
                feeding_score    = np.random.uniform(0.0, 0.2)
                movement_score   = np.random.uniform(0.0, 0.2)
                lethargy         = 1
                nasal_discharge  = 1
                skin_lesions     = 1
                diarrhea         = 1
                lameness         = np.random.choice([0, 1], p=[0.4, 0.6])

            else:
                # HEALTHY fallback
                health_status    = 'Healthy'
                temperature      = temp_healthy
                heart_rate       = heart_rate_h
                respiratory_rate = resp_rate_h
                feeding_score    = np.random.uniform(0.7, 1.0)
                movement_score   = np.random.uniform(0.7, 1.0)
                lethargy         = 0
                nasal_discharge  = 0
                skin_lesions     = 0
                diarrhea         = 0
                lameness         = 0

            records.append({
                'animal_id':        f"{species[:3].upper()}-{np.random.randint(1000, 9999)}",
                'farm':             np.random.choice(FARMS),
                'species':          species,
                'age_months':       np.random.randint(3, 72),
                'weight_kg':        round(weight, 1),
                'temperature_C':    round(temperature, 1),
                'heart_rate_bpm':   round(heart_rate, 0),
                'respiratory_rate': round(respiratory_rate, 0),
                'feeding_score':    round(feeding_score, 2),   # 0–1 scale
                'movement_score':   round(movement_score, 2),  # 0–1 scale
                'lethargy':         int(lethargy),
                'nasal_discharge':  int(nasal_discharge),
                'skin_lesions':     int(skin_lesions),
                'diarrhea':         int(diarrhea),
                'lameness':         int(lameness),
                'health_status':    health_status,
            })

    df = pd.DataFrame(records)
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)


# =============================================================================
# 2. DATA PREPROCESSING MODULE
# =============================================================================

class DataPreprocessor:
    """Handles encoding, scaling and train/test splitting."""

    def __init__(self):
        self.species_encoder = LabelEncoder()
        self.farm_encoder    = LabelEncoder()
        self.label_encoder   = LabelEncoder()
        self.scaler          = StandardScaler()
        self.feature_cols    = []

    def fit_transform(self, df):
        df = df.copy()
        df['species_enc'] = self.species_encoder.fit_transform(df['species'])
        df['farm_enc']    = self.farm_encoder.fit_transform(df['farm'])

        self.feature_cols = [
            'species_enc', 'farm_enc', 'age_months', 'weight_kg',
            'temperature_C', 'heart_rate_bpm', 'respiratory_rate',
            'feeding_score', 'movement_score', 'lethargy',
            'nasal_discharge', 'skin_lesions', 'diarrhea', 'lameness'
        ]

        X = df[self.feature_cols].values
        y = self.label_encoder.fit_transform(df['health_status'])

        X = self.scaler.fit_transform(X)
        return X, y

    def transform(self, df):
        df = df.copy()
        df['species_enc'] = self.species_encoder.transform(df['species'])
        df['farm_enc']    = self.farm_encoder.transform(df['farm'])
        X = df[self.feature_cols].values
        return self.scaler.transform(X)

    def decode_label(self, encoded):
        return self.label_encoder.inverse_transform([encoded])[0]

    def get_classes(self):
        return list(self.label_encoder.classes_)


# =============================================================================
# 3. RANDOM FOREST CLASSIFIER
# =============================================================================

class LivestockRandomForest:
    """
    Random Forest classifier for livestock disease prediction.
    Trained on health parameters: temperature, heart rate, feeding score, etc.
    """

    def __init__(self, n_estimators=150, max_depth=12, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators  = n_estimators,
            max_depth      = max_depth,
            min_samples_split = 4,
            min_samples_leaf  = 2,
            class_weight   = 'balanced',
            random_state   = random_state,
            n_jobs         = -1
        )
        self.preprocessor = DataPreprocessor()
        self.is_trained    = False

    def train(self, df):
        X, y = self.preprocessor.fit_transform(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y)

        self.model.fit(X_train, y_train)
        self.is_trained = True

        # ── Evaluation ────────────────────────────────────────────────────
        y_pred = self.model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='accuracy')

        print("\n" + "="*60)
        print("  RANDOM FOREST CLASSIFIER — TRAINING RESULTS")
        print("="*60)
        print(f"  Test Accuracy  : {acc*100:.2f}%")
        print(f"  CV Mean Acc    : {cv_scores.mean()*100:.2f}% "
              f"(±{cv_scores.std()*100:.2f}%)")
        print("\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=self.preprocessor.get_classes()))
        print("="*60)

        return acc, cv_scores

    def predict(self, animal_record: dict):
        """Predict health status for a single animal record (dict)."""
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")

        df_input = pd.DataFrame([animal_record])
        X = self.preprocessor.transform(df_input)
        pred_encoded = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]

        predicted_class = self.preprocessor.decode_label(pred_encoded)
        classes         = self.preprocessor.get_classes()

        prob_dict = {cls: round(float(p)*100, 2)
                     for cls, p in zip(classes, probabilities)}
        confidence = round(float(probabilities[pred_encoded])*100, 2)

        return {
            'prediction':   predicted_class,
            'confidence':   confidence,
            'probabilities': prob_dict
        }

    def feature_importance(self):
        """Returns feature importance ranking."""
        cols  = self.preprocessor.feature_cols
        imps  = self.model.feature_importances_
        fi_df = pd.DataFrame({'Feature': cols, 'Importance': imps})
        return fi_df.sort_values('Importance', ascending=False)


# =============================================================================
# 4. RULE-BASED ENGINE
# =============================================================================

class RuleBasedEngine:
    """
    Expert rule-based engine that maps clinical symptoms and vitals
    to disease alerts, severity levels, and veterinary recommendations.

    Rules are derived from established veterinary knowledge for the
    six species monitored: Goat, Cattle, Poultry, Guinea Fowl, Pig, Rabbit.
    """

    # Normal temperature ranges (°C) per species
    TEMP_NORMAL = {
        'Cattle':      (37.8, 39.2),
        'Goat':        (38.5, 40.0),
        'Poultry':     (40.6, 43.0),
        'Guinea_Fowl': (40.0, 42.5),
        'Pig':         (38.0, 39.5),
        'Rabbit':      (38.0, 39.5),
    }

    # Normal heart rate (bpm) per species
    HEART_RATE_NORMAL = {
        'Cattle':      (48,  84),
        'Goat':        (70,  95),
        'Poultry':     (250, 310),
        'Guinea_Fowl': (240, 300),
        'Pig':         (60,  90),
        'Rabbit':      (180, 250),
    }

    def __init__(self):
        self.rules = self._define_rules()

    def _define_rules(self):
        """Define expert rules as a list of (condition_fn, result_dict) pairs."""
        rules = [

            # ── FOOT-AND-MOUTH DISEASE ──────────────────────────────────
            {
                'id':       'R01',
                'name':     'Foot-and-Mouth Disease Alert',
                'species':  ['Cattle', 'Goat', 'Pig'],
                'condition': lambda r: (
                    r['temperature_C'] > self._temp_upper(r['species']) + 1.0
                    and r['skin_lesions'] == 1
                    and r['lameness'] == 1
                    and r['feeding_score'] < 0.4
                ),
                'disease':   'Foot-and-Mouth Disease',
                'severity':  'HIGH',
                'action':    [
                    'Immediately isolate the affected animal from the herd.',
                    'Contact a licensed veterinarian for clinical confirmation.',
                    'Do NOT move animals off the farm — notify Ghana Veterinary Services.',
                    'Disinfect shared water troughs, feeding areas, and footpaths.',
                    'Suspend sale of animals and animal products pending clearance.',
                ]
            },

            # ── NEWCASTLE DISEASE ───────────────────────────────────────
            {
                'id':       'R02',
                'name':     'Newcastle Disease Alert',
                'species':  ['Poultry', 'Guinea_Fowl'],
                'condition': lambda r: (
                    r['temperature_C'] > self._temp_upper(r['species'])
                    and r['nasal_discharge'] == 1
                    and r['feeding_score'] < 0.35
                    and r['respiratory_rate'] > self._resp_upper(r['species'])
                ),
                'disease':   'Newcastle Disease',
                'severity':  'HIGH',
                'action':    [
                    'Quarantine the affected flock immediately.',
                    'Report to Ghana Veterinary Services for official response.',
                    'Implement strict biosecurity — restrict access to poultry house.',
                    'Ensure all remaining birds are vaccinated if unvaccinated.',
                    'Collect dead birds for post-mortem examination.',
                ]
            },

            # ── AFRICAN SWINE FEVER ─────────────────────────────────────
            {
                'id':       'R03',
                'name':     'African Swine Fever Alert',
                'species':  ['Pig'],
                'condition': lambda r: (
                    r['temperature_C'] > self._temp_upper(r['species']) + 2.0
                    and r['lethargy'] == 1
                    and r['skin_lesions'] == 1
                    and r['diarrhea'] == 1
                    and r['feeding_score'] < 0.2
                ),
                'disease':   'African Swine Fever',
                'severity':  'CRITICAL',
                'action':    [
                    'CRITICAL: African Swine Fever has no cure — act immediately.',
                    'Isolate all pigs on the farm and place under strict quarantine.',
                    'Notify Ghana Veterinary Services and MOFAD immediately.',
                    'Do NOT sell, slaughter, or move pigs without veterinary approval.',
                    'Disinfect all pig pens, equipment, and clothing of farm workers.',
                    'Implement total lockdown of pig area to prevent spread.',
                ]
            },

            # ── PASTEURELLOSIS (RABBIT / GOAT) ──────────────────────────
            {
                'id':       'R04',
                'name':     'Pasteurellosis (Snuffles) Alert',
                'species':  ['Rabbit', 'Goat'],
                'condition': lambda r: (
                    r['nasal_discharge'] == 1
                    and r['respiratory_rate'] > self._resp_upper(r['species'])
                    and r['lethargy'] == 1
                    and r['feeding_score'] < 0.45
                ),
                'disease':   'Pasteurellosis',
                'severity':  'MEDIUM',
                'action':    [
                    'Separate affected animals from the group.',
                    'Consult a veterinarian for antibiotic treatment (e.g., oxytetracycline).',
                    'Improve ventilation and reduce overcrowding in pens.',
                    'Monitor remaining animals for similar symptoms daily.',
                    'Review sanitation practices — disinfect hutches/pens.',
                ]
            },

            # ── FEVER WARNING (GENERAL) ─────────────────────────────────
            {
                'id':       'R05',
                'name':     'General Fever Warning',
                'species':  ['Goat', 'Cattle', 'Poultry', 'Guinea_Fowl', 'Pig', 'Rabbit'],
                'condition': lambda r: (
                    r['temperature_C'] > self._temp_upper(r['species']) + 0.5
                    and r['lethargy'] == 1
                ),
                'disease':   'Fever / Undiagnosed Illness',
                'severity':  'MEDIUM',
                'action':    [
                    'Monitor animal closely every 4–6 hours.',
                    'Ensure access to clean water and shade.',
                    'Separate from other animals as a precaution.',
                    'Contact a veterinarian if fever persists beyond 24 hours.',
                ]
            },

            # ── POOR FEEDING ALERT ──────────────────────────────────────
            {
                'id':       'R06',
                'name':     'Poor Feeding Behaviour Alert',
                'species':  ['Goat', 'Cattle', 'Poultry', 'Guinea_Fowl', 'Pig', 'Rabbit'],
                'condition': lambda r: (
                    r['feeding_score'] < 0.3
                    and r['movement_score'] < 0.3
                    and r['lethargy'] == 1
                ),
                'disease':   'Suspected Illness (Anorexia + Lethargy)',
                'severity':  'MEDIUM',
                'action':    [
                    'Record the duration of reduced feeding.',
                    'Check for other symptoms: discharge, lesions, diarrhoea.',
                    'Administer oral rehydration salts if dehydration is suspected.',
                    'Consult a veterinarian if condition does not improve in 12 hours.',
                ]
            },

            # ── HEALTHY CONFIRMATION ─────────────────────────────────────
            {
                'id':       'R07',
                'name':     'Animal Appears Healthy',
                'species':  ['Goat', 'Cattle', 'Poultry', 'Guinea_Fowl', 'Pig', 'Rabbit'],
                'condition': lambda r: (
                    self._in_range(r['temperature_C'],
                                   *self.TEMP_NORMAL.get(r['species'], (38.0, 41.0)))
                    and r['feeding_score'] > 0.65
                    and r['movement_score'] > 0.65
                    and r['lethargy'] == 0
                    and r['nasal_discharge'] == 0
                    and r['skin_lesions'] == 0
                ),
                'disease':   'Healthy',
                'severity':  'NONE',
                'action':    [
                    'Continue routine monitoring.',
                    'Ensure vaccination schedule is up to date.',
                    'Maintain clean feeding and watering stations.',
                ]
            },
        ]
        return rules

    # ── Helper methods ─────────────────────────────────────────────────────

    def _temp_upper(self, species):
        return self.TEMP_NORMAL.get(species, (38.0, 41.0))[1]

    def _resp_upper(self, species):
        # Approximate upper respiratory rate per species
        limits = {
            'Cattle': 30, 'Goat': 25,
            'Poultry': 38, 'Guinea_Fowl': 36,
            'Pig': 25, 'Rabbit': 65
        }
        return limits.get(species, 35)

    def _in_range(self, value, low, high):
        return low <= value <= high

    def evaluate(self, animal_record: dict):
        """
        Evaluate all rules against an animal record.
        Returns matched rules sorted by severity.
        """
        matched = []
        species = animal_record.get('species', '')

        for rule in self.rules:
            if species not in rule['species']:
                continue
            try:
                if rule['condition'](animal_record):
                    matched.append({
                        'rule_id':    rule['id'],
                        'rule_name':  rule['name'],
                        'disease':    rule['disease'],
                        'severity':   rule['severity'],
                        'actions':    rule['action'],
                    })
            except Exception:
                pass

        # Sort: CRITICAL > HIGH > MEDIUM > NONE
        severity_order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'NONE': 3}
        matched.sort(key=lambda x: severity_order.get(x['severity'], 99))
        return matched


# =============================================================================
# 5. INTEGRATED HEALTH MONITORING SYSTEM
# =============================================================================

class LivestockHealthMonitoringSystem:
    """
    Integrated system combining:
      - Random Forest Classifier  (ML-based disease prediction)
      - Rule-Based Engine         (Expert system recommendations)
      - Alert Generator           (Severity-based alerts)
    """

    def __init__(self):
        self.rf_model   = LivestockRandomForest()
        self.rule_engine = RuleBasedEngine()
        self.trained     = False

    def train(self, df=None):
        """Train the Random Forest model on farm data."""
        if df is None:
            print("[INFO] No dataset provided. Generating synthetic farm data...")
            df = generate_livestock_dataset(n_samples=1200)

        print(f"[INFO] Dataset loaded: {len(df)} records, "
              f"{df['health_status'].nunique()} health classes.")
        print(f"       Class distribution:\n"
              f"{df['health_status'].value_counts().to_string()}\n")

        self.rf_model.train(df)
        self.trained = True
        return df

    def assess_animal(self, animal_record: dict, verbose=True):
        """
        Full health assessment pipeline for one animal.

        Args:
            animal_record: dict with keys matching feature columns
            verbose: print formatted report

        Returns:
            dict with ML prediction, rule matches, and final recommendation
        """
        if not self.trained:
            raise RuntimeError("System must be trained before assessment.")

        # Step 1 — ML Prediction
        ml_result = self.rf_model.predict(animal_record)

        # Step 2 — Rule-Based Evaluation
        rule_matches = self.rule_engine.evaluate(animal_record)

        # Step 3 — Determine final alert level
        if rule_matches:
            top_severity = rule_matches[0]['severity']
            top_disease  = rule_matches[0]['disease']
            top_actions  = rule_matches[0]['actions']
        else:
            top_severity = 'LOW'
            top_disease  = ml_result['prediction']
            top_actions  = ['Routine monitoring — no immediate concerns.']

        result = {
            'animal_id':         animal_record.get('animal_id', 'N/A'),
            'farm':              animal_record.get('farm', 'N/A'),
            'species':           animal_record['species'],
            'ml_prediction':     ml_result['prediction'],
            'ml_confidence':     ml_result['confidence'],
            'ml_probabilities':  ml_result['probabilities'],
            'rule_matches':      rule_matches,
            'final_disease':     top_disease,
            'alert_level':       top_severity,
            'recommendations':   top_actions,
        }

        if verbose:
            self._print_report(result, animal_record)

        return result

    def _print_report(self, result, record):
        """Print a formatted health assessment report."""
        SEVERITY_SYMBOLS = {
            'CRITICAL': '🔴 CRITICAL',
            'HIGH':     '🟠 HIGH',
            'MEDIUM':   '🟡 MEDIUM',
            'NONE':     '🟢 HEALTHY',
            'LOW':      '🟢 LOW',
        }

        print("\n" + "="*62)
        print("   LIVESTOCK HEALTH ASSESSMENT REPORT")
        print("   AI-Based Livestock Health Monitoring System — ATU 2026")
        print("="*62)
        print(f"  Animal ID  : {result['animal_id']}")
        print(f"  Farm       : {result['farm']}")
        print(f"  Species    : {result['species']}")
        print(f"  Age        : {record.get('age_months', 'N/A')} months")
        print(f"  Weight     : {record.get('weight_kg', 'N/A')} kg")
        print()
        print("  ── Vital Signs ──────────────────────────────────────")
        print(f"  Temperature    : {record.get('temperature_C', 'N/A')} °C")
        print(f"  Heart Rate     : {record.get('heart_rate_bpm', 'N/A')} bpm")
        print(f"  Resp. Rate     : {record.get('respiratory_rate', 'N/A')} breaths/min")
        print(f"  Feeding Score  : {record.get('feeding_score', 'N/A')} / 1.0")
        print(f"  Movement Score : {record.get('movement_score', 'N/A')} / 1.0")
        print()
        print("  ── Observed Symptoms ────────────────────────────────")
        symptoms = {
            'Lethargy':         record.get('lethargy', 0),
            'Nasal Discharge':  record.get('nasal_discharge', 0),
            'Skin Lesions':     record.get('skin_lesions', 0),
            'Diarrhea':         record.get('diarrhea', 0),
            'Lameness':         record.get('lameness', 0),
        }
        for sym, val in symptoms.items():
            print(f"  {sym:20s}: {'YES ⚠' if val else 'No'}")
        print()
        print("  ── ML Classifier (Random Forest) ────────────────────")
        print(f"  Predicted Disease  : {result['ml_prediction']}")
        print(f"  Confidence         : {result['ml_confidence']}%")
        print("  Class Probabilities:")
        for cls, prob in sorted(result['ml_probabilities'].items(),
                                key=lambda x: -x[1]):
            bar = '█' * int(prob / 5)
            print(f"    {cls:30s}: {prob:6.2f}%  {bar}")
        print()
        print("  ── Rule-Based Engine ────────────────────────────────")
        if result['rule_matches']:
            for rm in result['rule_matches']:
                print(f"  [{rm['rule_id']}] {rm['rule_name']}")
                print(f"       Severity : {rm['severity']}")
        else:
            print("  No critical rules triggered.")
        print()
        print("  ── FINAL ASSESSMENT ─────────────────────────────────")
        sev_label = SEVERITY_SYMBOLS.get(result['alert_level'], result['alert_level'])
        print(f"  Alert Level : {sev_label}")
        print(f"  Diagnosis   : {result['final_disease']}")
        print()
        print("  ── Veterinary Recommendations ───────────────────────")
        for i, action in enumerate(result['recommendations'], 1):
            print(f"  {i}. {action}")
        print("="*62 + "\n")

    def batch_assess(self, df: pd.DataFrame):
        """Run assessment on multiple animals. Returns summary DataFrame."""
        results = []
        for _, row in df.iterrows():
            r = row.to_dict()
            # Ensure required keys exist
            r.setdefault('farm', 'Unknown_Farm')
            r.setdefault('animal_id', 'N/A')
            res = self.assess_animal(r, verbose=False)
            results.append({
                'animal_id':     res['animal_id'],
                'farm':          res['farm'],
                'species':       res['species'],
                'ml_prediction': res['ml_prediction'],
                'ml_confidence': res['ml_confidence'],
                'alert_level':   res['alert_level'],
                'final_disease': res['final_disease'],
            })
        return pd.DataFrame(results)

    def feature_importance_report(self):
        """Display feature importance from the Random Forest model."""
        fi = self.rf_model.feature_importance()
        print("\n  FEATURE IMPORTANCE (Random Forest)")
        print("  " + "-"*40)
        for _, row in fi.iterrows():
            bar = '█' * int(row['Importance'] * 100)
            print(f"  {row['Feature']:22s}: {row['Importance']:.4f}  {bar}")
        print()


# =============================================================================
# 6. MAIN — DEMONSTRATION
# =============================================================================

if __name__ == '__main__':

    print("\n" + "█"*62)
    print("  AI-BASED LIVESTOCK HEALTH MONITORING SYSTEM")
    print("  Accra Technical University — HND Computer Science 2026")
    print("  Case Study: D.I.S Farms | Nyamekye Farms | MaxMab Farms")
    print("█"*62)

    # ── Initialise and train the system ───────────────────────────────────
    system = LivestockHealthMonitoringSystem()
    dataset = system.train()

    # ── Feature Importance Report ─────────────────────────────────────────
    system.feature_importance_report()

    # ── Test Case 1: Cattle with Foot-and-Mouth Disease symptoms ──────────
    cattle_fmd = {
        'animal_id':        'CAT-3892',
        'farm':             'DIS_Farms',
        'species':          'Cattle',
        'age_months':       36,
        'weight_kg':        310.0,
        'temperature_C':    41.5,   # above normal (37.8–39.2)
        'heart_rate_bpm':   85,
        'respiratory_rate': 34,
        'feeding_score':    0.15,
        'movement_score':   0.12,
        'lethargy':         1,
        'nasal_discharge':  1,
        'skin_lesions':     1,
        'diarrhea':         1,
        'lameness':         1,
    }
    system.assess_animal(cattle_fmd)

    # ── Test Case 2: Poultry with Newcastle Disease symptoms ──────────────
    poultry_nd = {
        'animal_id':        'POL-2271',
        'farm':             'Nyamekye_Farms',
        'species':          'Poultry',
        'age_months':       8,
        'weight_kg':        1.8,
        'temperature_C':    43.2,   # above normal (40.6–43.0)
        'heart_rate_bpm':   340,
        'respiratory_rate': 46,
        'feeding_score':    0.08,
        'movement_score':   0.12,
        'lethargy':         1,
        'nasal_discharge':  1,
        'skin_lesions':     0,
        'diarrhea':         1,
        'lameness':         1,
    }
    system.assess_animal(poultry_nd)

    # ── Test Case 3: Pig with African Swine Fever symptoms ───────────────
    pig_asf = {
        'animal_id':        'PIG-5543',
        'farm':             'MaxMab_Farms',
        'species':          'Pig',
        'age_months':       18,
        'weight_kg':        88.0,
        'temperature_C':    42.8,   # way above normal (38.0–39.5)
        'heart_rate_bpm':   105,
        'respiratory_rate': 32,
        'feeding_score':    0.05,
        'movement_score':   0.05,
        'lethargy':         1,
        'nasal_discharge':  1,
        'skin_lesions':     1,
        'diarrhea':         1,
        'lameness':         1,
    }
    system.assess_animal(pig_asf)

    # ── Test Case 4: Healthy Goat ─────────────────────────────────────────
    healthy_goat = {
        'animal_id':        'GOA-1120',
        'farm':             'DIS_Farms',
        'species':          'Goat',
        'age_months':       24,
        'weight_kg':        42.0,
        'temperature_C':    38.9,   # normal (38.5–40.0)
        'heart_rate_bpm':   78,
        'respiratory_rate': 19,
        'feeding_score':    0.88,
        'movement_score':   0.91,
        'lethargy':         0,
        'nasal_discharge':  0,
        'skin_lesions':     0,
        'diarrhea':         0,
        'lameness':         0,
    }
    system.assess_animal(healthy_goat)

    # ── Test Case 5: Rabbit with Pasteurellosis ───────────────────────────
    rabbit_past = {
        'animal_id':        'RAB-0871',
        'farm':             'Nyamekye_Farms',
        'species':          'Rabbit',
        'age_months':       6,
        'weight_kg':        2.3,
        'temperature_C':    40.2,   # above normal (38.0–39.5)
        'heart_rate_bpm':   260,
        'respiratory_rate': 70,
        'feeding_score':    0.22,
        'movement_score':   0.31,
        'lethargy':         1,
        'nasal_discharge':  1,
        'skin_lesions':     0,
        'diarrhea':         0,
        'lameness':         0,
    }
    system.assess_animal(rabbit_past)

    # ── Batch Assessment Summary ──────────────────────────────────────────
    print("\n  BATCH ASSESSMENT — Sample of 15 animals across all farms")
    sample_df = dataset.sample(15, random_state=7).reset_index(drop=True)
    summary = system.batch_assess(sample_df)
    print(summary.to_string(index=False))
    print()
