#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend
import matplotlib.pyplot as plt
import shap
import time 
import warnings
warnings.filterwarnings('ignore')
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import io
import nltk
from nltk.stem.lancaster import LancasterStemmer
import json
import random
import numpy as np
import tensorflow as tf

# Initialize stemmer
stemmer = LancasterStemmer()

# Global variables for chatbot
chat_model = None
chat_words = None
chat_labels = None
chat_data = None

def init_chatbot():
    """Initialize chatbot model and components"""
    global chat_model, chat_words, chat_labels, chat_data
    
    try:
        print("Initializing chatbot...")
        
        # Load intents
        with open("sample.json", encoding="utf-8") as f:
            chat_data = json.load(f)
        print("✓ Loaded intents data")
        
        # Load processed data
        with open("assets/input_data.pickle", "rb") as f:
            chat_words, chat_labels, chat_training, chat_output = pickle.load(f)
        print("✓ Loaded processed data")
        
        # Load model
        chat_model = tf.keras.models.load_model("assets/chatbot_model.keras")
        print("✓ Loaded chatbot model")
        
        print("Chatbot initialized successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error initializing chatbot: {e}")
        # Create a simple fallback dataset
        create_fallback_chatbot()
        return False

def create_fallback_chatbot():
    """Create a simple fallback chatbot if ML model fails"""
    global chat_data, chat_words, chat_labels
    
    print("Creating fallback chatbot...")
    
    # Simple intents for fallback
    chat_data = {
        "intents": [
            {
                "tag": "greeting",
                "patterns": ["hi", "hello", "hey", "good morning", "good afternoon"],
                "responses": ["Hello! I'm your health assistant. How can I help with heart disease prediction today?"]
            },
            {
                "tag": "prediction",
                "patterns": ["predict", "prediction", "how does it work", "model"],
                "responses": ["I analyze health parameters like age, BP, cholesterol to predict heart disease risk using AI."]
            },
            {
                "tag": "features", 
                "patterns": ["what data", "parameters", "features", "what do I need"],
                "responses": ["Need: age, gender, BP, cholesterol, smoking status, diabetes, BMI, and heart rate."]
            },
            {
                "tag": "health",
                "patterns": ["health tips", "healthy heart", "prevent", "exercise", "diet"],
                "responses": ["Exercise regularly, eat balanced diet, avoid smoking, manage stress, monitor BP & cholesterol."]
            },
            {
                "tag": "thanks",
                "patterns": ["thank you", "thanks", "appreciate"],
                "responses": ["You're welcome! Stay heart healthy! ❤️"]
            },
            {
                "tag": "fallback",
                "patterns": [""],
                "responses": ["I can help with heart disease predictions, health tips, and explain how our AI system works!"]
            }
        ]
    }
    
    # Create simple word list
    chat_words = ['health', 'heart', 'predict', 'help', 'hello', 'hi', 'thanks']
    chat_labels = ['greeting', 'prediction', 'features', 'health', 'thanks', 'fallback']
    
    print("✓ Fallback chatbot created")

def simple_bag_of_words(s, words):
    """Simple bag of words implementation"""
    bag = [0 for _ in range(len(words))]
    s_words = nltk.word_tokenize(s.lower())
    
    for se in s_words:
        for i, w in enumerate(words):
            if w == se:
                bag[i] = 1
                
    return np.array(bag)

def get_simple_response(inp):
    """Simple rule-based response matching"""
    inp_lower = inp.lower()
    
    # Check each intent
    for intent in chat_data["intents"]:
        for pattern in intent["patterns"]:
            if pattern in inp_lower:
                return random.choice(intent["responses"])
    
    # Fallback response
    return random.choice([tg["responses"] for tg in chat_data["intents"] if tg["tag"] == "fallback"][0])

def get_chat_response(inp):
    """Get chatbot response - tries ML model first, falls back to simple matching"""
    if not inp or len(inp.strip()) < 2:
        return "Please type a longer message (at least 2 characters)."
    
    # Clean input
    inp = inp.strip()
    
    try:
        # Try ML model first if available
        if chat_model is not None and chat_words is not None:
            bow = simple_bag_of_words(inp, chat_words)
            results = chat_model.predict(np.array([bow]), verbose=0)[0]
            results_index = np.argmax(results)
            tag = chat_labels[results_index]

            if results[results_index] > 0.5:  # Lower confidence threshold for fallback
                for tg in chat_data["intents"]:
                    if tg["tag"] == tag:
                        return random.choice(tg["responses"])
        
        # Fall back to simple matching
        return get_simple_response(inp)
        
    except Exception as e:
        print(f"Chatbot error: {e}")
        # Final fallback
        return get_simple_response(inp)

# Initialize chatbot when app starts


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///heart_disease.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Load the trained model
try:
    with open('best_model.pkl', 'rb') as f:
        artifact = pickle.load(f)
    model = artifact['pipeline']
    label_classes = artifact['label_encoder_classes_']
    print("Model loaded successfully!")
    print(f"Classes: {label_classes}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    label_classes = None

# Disease information database
DISEASE_INFO = {
    0: {
        'name': 'No Disease',
        'description': 'No significant heart disease detected.',
        'treatment': 'Maintain healthy lifestyle with regular exercise and balanced diet.',
        'medication': 'No specific medication required.',
        'diet': 'Mediterranean diet rich in fruits, vegetables, whole grains, and lean proteins.',
        'lifestyle': 'Regular exercise, stress management, adequate sleep.'
    },
    1: {
        'name': 'Coronary Artery Disease',
        'description': 'Narrowing or blockage of coronary arteries due to plaque buildup.',
        'treatment': 'Medication, angioplasty with stenting, or coronary artery bypass surgery.',
        'medication': 'Statins, beta-blockers, aspirin, ACE inhibitors.',
        'diet': 'Low-sodium, low-fat diet. Focus on whole grains, fruits, vegetables.',
        'lifestyle': 'Smoking cessation, regular exercise, weight management.'
    },
    2: {
        'name': 'Heart Arrhythmias',
        'description': 'Irregular heartbeats that can be too fast, too slow, or erratic.',
        'treatment': 'Medication, cardioversion, catheter ablation, pacemaker implantation.',
        'medication': 'Beta-blockers, calcium channel blockers, anti-arrhythmic drugs.',
        'diet': 'Limit caffeine and alcohol. Maintain electrolyte balance.',
        'lifestyle': 'Stress reduction, regular monitoring, avoid triggers.'
    },
    3: {
        'name': 'Heart Valve Disease',
        'description': 'Damage to one or more of the heart\'s four valves.',
        'treatment': 'Medication, valve repair, or valve replacement surgery.',
        'medication': 'Diuretics, blood thinners, medications to control heart rate.',
        'diet': 'Low-sodium diet to reduce fluid retention.',
        'lifestyle': 'Regular follow-ups, dental hygiene to prevent infections.'
    },
    4: {
        'name': 'Pericardial Disease',
        'description': 'Inflammation or other problems with the pericardium (heart lining).',
        'treatment': 'Anti-inflammatory medications, pericardiocentesis, pericardiectomy.',
        'medication': 'NSAIDs, colchicine, corticosteroids for inflammation.',
        'diet': 'Anti-inflammatory diet rich in omega-3 fatty acids.',
        'lifestyle': 'Rest during acute phase, gradual return to activities.'
    }
}

# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    created_at = db.Column(db.DateTime, server_default=db.func.now())

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    prediction_result = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    input_data = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())
    
    user = db.relationship('User', backref=db.backref('predictions', lazy=True))

# Feature names based on the model training
FEATURE_NAMES = ['Sex_male', 'age', 'currentSmoker', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 
                'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate','glucose']

# Feature descriptions for the form
FEATURE_DESCRIPTIONS = {
    'Sex_male': 'Sex (1 = male; 0 = female)',
    'age': 'Age in years',
    
    'currentSmoker': 'Currently Smoker (0=No, 1=Yes)',
    'cigsPerDay': 'Cigrates per day (count)',
    'BPMeds': 'Do you have Blood Pressure (0=No, 1=Yes)',
    'prevalentStroke': 'Do you have Stroke (0=No, 1=Yes))',
    'prevalentHyp': 'Do you have Hyper Tension (0=No, 1=Yes))',
    'diabetes': 'Do you have diabetes (0=No, 1=Yes))',
    'totChol': 'Cholostral in your body',
    'sysBP': 'systolic blood pressure.',
    'diaBP': 'diastolic blood pressure',
    'BMI': 'Body Mask Index ',
    'heartRate': 'Heart Rate Value',
    'glucose': 'glucose Level of your body'
}

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        age = request.form.get('age')
        gender = request.form.get('gender')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists!', 'error')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already exists!', 'error')
            return render_template('register.html')
        
        user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password),
            age=age,
            gender=gender
        )
        
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))

# make sure these imports exist near the top:
# import os, numpy as np, matplotlib.pyplot as plt, shap
# from flask import url_for

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    # Helper: save current Matplotlib figure to static/<rel_web_path> and return that web path (forward slashes)
    def _savefig(rel_web_path: str):
        rel_web_path = rel_web_path.replace("\\", "/")
        static_root = app.static_folder  # typically "<project>/static"
        abs_path = os.path.join(static_root, *rel_web_path.split("/"))
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(abs_path, dpi=150, bbox_inches='tight')
        plt.close()
        return rel_web_path  # use with url_for('static', filename=rel_web_path)

    if request.method == 'POST':
        try:
            # --------------------------
            # Parse form into features
            # --------------------------
            features = []
            for feature in FEATURE_NAMES:
                value = request.form[feature]
                if feature in ['Sex_male', 'age', 'currentSmoker', 'cigsPerDay',
                               'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes']:
                    features.append(int(value))
                else:
                    features.append(float(value))

            input_df = pd.DataFrame([features], columns=FEATURE_NAMES)

            # --------------------------
            # Model inference
            # --------------------------
            pred = model.predict(input_df)[0]
            pred_int = int(pred)
            proba = model.predict_proba(input_df)[0]
            confidence = float(proba[pred_int])

            # --------------------------
            # Domain info
            # --------------------------
            disease_info = DISEASE_INFO.get(pred_int, DISEASE_INFO[0])

            # --------------------------
            # SHAP explanations (stable with names)
            # --------------------------
            shap_plots = None
            try:
                X_processed = input_df  # if you later add preprocessing, swap to transformed matrix

                # Locate the classifier (inside Pipeline or standalone)
                print("Pipeline steps:", getattr(model, "named_steps", {}).keys()
                      if hasattr(model, "named_steps") else "not a pipeline")
                classifier = None
                if hasattr(model, "named_steps"):
                    for name, step in model.named_steps.items():
                        print(f"Step: {name}, Type: {type(step)}")
                        if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                            classifier = step
                    if classifier is None:
                        classifier = list(model.named_steps.values())[-1]
                else:
                    classifier = model
                print(f"Using classifier for SHAP: {type(classifier)}")

                # Build explainer (tree models → TreeExplainer)
                explainer = shap.TreeExplainer(classifier)
                shap_vals = explainer.shap_values(X_processed)

                # Normalize shapes (binary vs multiclass)
                if isinstance(shap_vals, list):  # multiclass
                    sv_1d = np.asarray(shap_vals[pred_int], dtype=float).reshape(1, -1)[0]
                    base_value = explainer.expected_value[pred_int] if isinstance(
                        explainer.expected_value, (list, np.ndarray)
                    ) else explainer.expected_value
                else:  # binary / single-output
                    sv_1d = np.asarray(shap_vals, dtype=float).reshape(1, -1)[0]
                    base_value = explainer.expected_value

                base_value = float(np.asarray(base_value).reshape(-1)[0])
                n_features = int(len(sv_1d))

                # ---------- Resolve feature names that truly match SHAP vector ----------
                def _safe_list(x):
                    try:
                        return list(x) if x is not None else []
                    except Exception:
                        return []

                booster_names = []
                try:
                    booster = getattr(classifier, "get_booster", lambda: None)()
                    if booster is not None:
                        booster_names = _safe_list(getattr(booster, "feature_names", None))
                except Exception as e:
                    print(f"[INFO] booster feature_names unavailable: {e}")

                sk_names = _safe_list(getattr(classifier, "feature_names_in_", None))
                provided_names = _safe_list(FEATURE_NAMES)

                candidates = [
                    ("xgb_booster", booster_names),
                    ("sklearn_in", sk_names),
                    ("provided", provided_names),
                ]

                feat_names_list = None
                for tag, names in candidates:
                    if names and len(names) == n_features:
                        feat_names_list = [str(n) for n in names]
                        print(f"[OK] Using feature names from {tag} (count={len(feat_names_list)})")
                        break

                # If no exact match, align the closest candidate to length
                if feat_names_list is None:
                    closest = min(
                        ((tag, names) for tag, names in candidates if names),
                        key=lambda tn: abs(len(tn[1]) - n_features),
                        default=None
                    )
                    if closest:
                        tag, names = closest
                        print(f"[WARN] No exact name match. Aligning {tag}: {len(names)} -> {n_features}")
                        if len(names) >= n_features:
                            feat_names_list = [str(n) for n in names[:n_features]]
                        else:
                            if names:
                                pad = [f"{names[i % len(names)]}_pad{i}" for i in range(n_features - len(names))]
                                feat_names_list = [str(n) for n in names] + pad
                            else:
                                feat_names_list = [f"f{i}" for i in range(n_features)]
                    else:
                        print("[WARN] No feature names available; generating generic names.")
                        feat_names_list = [f"f{i}" for i in range(n_features)]

                print("n_features shap:", n_features)
                print("len(booster_names):", len(booster_names))
                print("len(sk_names):", len(sk_names))
                print("len(provided_names):", len(provided_names))
                print("sample names:", feat_names_list[:min(10, len(feat_names_list))])

                # Align data vector length to n_features
                data_vec = input_df.iloc[0].values
                if len(data_vec) != n_features:
                    print(f"[WARN] Data vector length {len(data_vec)} != {n_features}; aligning.")
                    if len(data_vec) > n_features:
                        data_vec = data_vec[:n_features]
                    else:
                        data_vec = np.pad(data_vec, (0, n_features - len(data_vec)))

                # Plotting
                plt.switch_backend('Agg')
                order = np.argsort(np.abs(sv_1d)).astype(int).tolist()
                uid = session["user_id"]

                # 1) Decision plot
                try:
                    plt.figure(figsize=(12, 5))
                    shap.decision_plot(
                        base_value=base_value,
                        shap_values=sv_1d,
                        feature_names=feat_names_list,
                        feature_order=order,
                        feature_display_range=slice(None),
                        show=False
                    )
                    dp_rel = _savefig(f"shap/decision_plot_{uid}.png")
                except Exception as e_dp:
                    print(f"[WARN] decision_plot with names failed: {e_dp}; retrying without names.")
                    plt.figure(figsize=(12, 5))
                    shap.decision_plot(base_value=base_value, shap_values=sv_1d, show=False)
                    dp_rel = _savefig(f"shap/decision_plot_{uid}.png")

                # 2) Waterfall plot
                try:
                    plt.figure(figsize=(12, 7))
                    shap.plots.waterfall(
                        shap.Explanation(
                            values=sv_1d,
                            base_values=base_value,
                            data=data_vec,
                            feature_names=feat_names_list
                        ),
                        show=False
                    )
                    wf_rel = _savefig(f"shap/waterfall_plot_{uid}.png")
                except Exception as e_wf:
                    print(f"[WARN] waterfall with names failed: {e_wf}; retrying minimal.")
                    plt.figure(figsize=(12, 7))
                    shap.plots.waterfall(shap.Explanation(values=sv_1d, base_values=base_value), show=False)
                    wf_rel = _savefig(f"shap/waterfall_plot_{uid}.png")

                # 3) Bar plot
                try:
                    plt.figure(figsize=(12, 7))
                    shap.plots.bar(
                        shap.Explanation(values=sv_1d, feature_names=feat_names_list),
                        show=False
                    )
                    bar_rel = _savefig(f"shap/bar_plot_{uid}.png")
                except Exception as e_bar:
                    print(f"[WARN] bar with names failed: {e_bar}; retrying values only.")
                    plt.figure(figsize=(12, 7))
                    shap.plots.bar(shap.Explanation(values=sv_1d), show=False)
                    bar_rel = _savefig(f"shap/bar_plot_{uid}.png")

                shap_plots = {
                    'decision_plot': dp_rel,
                    'waterfall_plot': wf_rel,
                    'bar_plot': bar_rel,
                }
                print("shap_plots==", shap_plots)

            except Exception as e:
                print(f"SHAP plots generation failed: {e}")
                import traceback; traceback.print_exc()
                shap_plots = None

            # --------------------------
            # Persist history
            # --------------------------
            history = PredictionHistory(
                user_id=session['user_id'],
                prediction_result=disease_info['name'],
                confidence=confidence,
                input_data=str(features)
            )
            db.session.add(history)
            db.session.commit()
            history_id = history.id

            # --------------------------
            # Render
            # --------------------------
            return render_template(
                'result.html',
                prediction=disease_info['name'],
                confidence=round(confidence * 100, 2),
                description=disease_info['description'],
                treatment=disease_info['treatment'],
                medication=disease_info['medication'],
                diet=disease_info['diet'],
                lifestyle=disease_info['lifestyle'],
                features=dict(zip(FEATURE_NAMES, features)),
                feature_descriptions=FEATURE_DESCRIPTIONS,
                shap_plots=shap_plots,history_id=history_id,  # Add this line
    username=session.get('username')
            )

        except Exception as e:
            flash(f'Error making prediction: {str(e)}', 'error')
            return redirect(url_for('predict'))

    # GET
    return render_template('predict.html', features=FEATURE_NAMES, descriptions=FEATURE_DESCRIPTIONS)




@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    predictions = PredictionHistory.query.filter_by(user_id=session['user_id']).order_by(PredictionHistory.created_at.desc()).all()
    return render_template('history.html', predictions=predictions)

@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    user = User.query.get(session['user_id'])
    return render_template('profile.html', user=user)
def generate_shap_plots(input_df, prediction_result, user_id):
    """Generate SHAP plots for PDF report"""
    try:
        # Use the same SHAP generation logic from predict route
        X_processed = input_df
        
        # Locate the classifier
        classifier = None
        if hasattr(model, "named_steps"):
            for name, step in model.named_steps.items():
                if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                    classifier = step
            if classifier is None:
                classifier = list(model.named_steps.values())[-1]
        else:
            classifier = model
        
        # Build explainer
        explainer = shap.TreeExplainer(classifier)
        shap_vals = explainer.shap_values(X_processed)
        
        # Get prediction class index
        pred_int = None
        for key, info in DISEASE_INFO.items():
            if info['name'] == prediction_result:
                pred_int = key
                break
        
        if pred_int is None:
            pred_int = 0
        
        # Normalize shapes
        if isinstance(shap_vals, list):  # multiclass
            sv_1d = np.asarray(shap_vals[pred_int], dtype=float).reshape(1, -1)[0]
            base_value = explainer.expected_value[pred_int] if isinstance(
                explainer.expected_value, (list, np.ndarray)
            ) else explainer.expected_value
        else:  # binary / single-output
            sv_1d = np.asarray(shap_vals, dtype=float).reshape(1, -1)[0]
            base_value = explainer.expected_value
        
        base_value = float(np.asarray(base_value).reshape(-1)[0])
        n_features = int(len(sv_1d))
        
        # Feature names resolution (same as in predict route)
        def _safe_list(x):
            try:
                return list(x) if x is not None else []
            except Exception:
                return []
        
        booster_names = []
        try:
            booster = getattr(classifier, "get_booster", lambda: None)()
            if booster is not None:
                booster_names = _safe_list(getattr(booster, "feature_names", None))
        except Exception:
            pass
        
        sk_names = _safe_list(getattr(classifier, "feature_names_in_", None))
        provided_names = _safe_list(FEATURE_NAMES)
        
        candidates = [
            ("xgb_booster", booster_names),
            ("sklearn_in", sk_names),
            ("provided", provided_names),
        ]
        
        feat_names_list = None
        for tag, names in candidates:
            if names and len(names) == n_features:
                feat_names_list = [str(n) for n in names]
                break
        
        if feat_names_list is None:
            closest = min(
                ((tag, names) for tag, names in candidates if names),
                key=lambda tn: abs(len(tn[1]) - n_features),
                default=None
            )
            if closest:
                tag, names = closest
                if len(names) >= n_features:
                    feat_names_list = [str(n) for n in names[:n_features]]
                else:
                    if names:
                        pad = [f"{names[i % len(names)]}_pad{i}" for i in range(n_features - len(names))]
                        feat_names_list = [str(n) for n in names] + pad
                    else:
                        feat_names_list = [f"f{i}" for i in range(n_features)]
            else:
                feat_names_list = [f"f{i}" for i in range(n_features)]
        
        # Data vector alignment
        data_vec = input_df.iloc[0].values
        if len(data_vec) != n_features:
            if len(data_vec) > n_features:
                data_vec = data_vec[:n_features]
            else:
                data_vec = np.pad(data_vec, (0, n_features - len(data_vec)))
        
        # Generate plots with higher DPI for better PDF quality
        plt.switch_backend('Agg')
        order = np.argsort(np.abs(sv_1d)).astype(int).tolist()
        
        shap_plots = {}
        timestamp = int(time.time())
        
        # Helper function to save plots for PDF
        def _save_pdf_plot(rel_web_path):
            rel_web_path = rel_web_path.replace("\\", "/")
            static_root = app.static_folder
            abs_path = os.path.join(static_root, *rel_web_path.split("/"))
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            plt.tight_layout()
            plt.savefig(abs_path, dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            return rel_web_path
        
        # 1) Waterfall plot
        try:
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(
                shap.Explanation(
                    values=sv_1d,
                    base_values=base_value,
                    data=data_vec,
                    feature_names=feat_names_list
                ),
                show=False
            )
            plt.title('Feature Impact Analysis', fontsize=12, pad=20)
            shap_plots['waterfall_plot'] = _save_pdf_plot(f"shap/pdf_waterfall_{user_id}_{timestamp}.png")
        except Exception:
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap.Explanation(values=sv_1d, base_values=base_value), show=False)
            plt.title('Feature Impact Analysis', fontsize=12, pad=20)
            shap_plots['waterfall_plot'] = _save_pdf_plot(f"shap/pdf_waterfall_{user_id}_{timestamp}.png")
        
        # 2) Bar plot
        try:
            plt.figure(figsize=(10, 6))
            shap.plots.bar(
                shap.Explanation(values=sv_1d, feature_names=feat_names_list),
                show=False
            )
            plt.title('Feature Importance', fontsize=12, pad=20)
            shap_plots['bar_plot'] = _save_pdf_plot(f"shap/pdf_bar_{user_id}_{timestamp}.png")
        except Exception:
            plt.figure(figsize=(10, 6))
            shap.plots.bar(shap.Explanation(values=sv_1d), show=False)
            plt.title('Feature Importance', fontsize=12, pad=20)
            shap_plots['bar_plot'] = _save_pdf_plot(f"shap/pdf_bar_{user_id}_{timestamp}.png")
        
        # 3) Decision plot
        try:
            plt.figure(figsize=(10, 8))
            shap.decision_plot(
                base_value=base_value,
                shap_values=sv_1d,
                feature_names=feat_names_list,
                feature_order=order,
                show=False
            )
            plt.title('Decision Process', fontsize=12, pad=20)
            shap_plots['decision_plot'] = _save_pdf_plot(f"shap/pdf_decision_{user_id}_{timestamp}.png")
        except Exception:
            plt.figure(figsize=(10, 8))
            shap.decision_plot(base_value=base_value, shap_values=sv_1d, show=False)
            plt.title('Decision Process', fontsize=12, pad=20)
            shap_plots['decision_plot'] = _save_pdf_plot(f"shap/pdf_decision_{user_id}_{timestamp}.png")
        
        return shap_plots
        
    except Exception as e:
        print(f"Error generating SHAP plots for PDF: {e}")
        return None
@app.route('/download_report/<int:history_id>')
def download_report(history_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Get prediction history and user info
    prediction = PredictionHistory.query.filter_by(id=history_id, user_id=session['user_id']).first()
    if not prediction:
        flash('Prediction not found!', 'error')
        return redirect(url_for('history'))
    
    user = User.query.get(session['user_id'])
    
    # Create PDF in memory
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        textColor=colors.HexColor('#2E86AB')
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=12,
        spaceAfter=12,
        textColor=colors.HexColor('#2E86AB')
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=10,
        spaceAfter=8,
        textColor=colors.HexColor('#444444')
    )
    
    normal_style = styles['Normal']
    
    # Build story (content)
    story = []
    
    # Title
    story.append(Paragraph("Heart Disease Prediction Report", title_style))
    story.append(Spacer(1, 0.2*inch))
    
    # User Information
    story.append(Paragraph("Patient Information", heading_style))
    user_data = [
        ["Name:", user.username],
        ["Email:", user.email],
        ["Age:", str(user.age) if user.age else "Not provided"],
        ["Gender:", user.gender if user.gender else "Not provided"]
    ]
    user_table = Table(user_data, colWidths=[1.5*inch, 4*inch])
    user_table.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, -1), 'Helvetica', 10),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F0F8FF')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(user_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Prediction Results
    story.append(Paragraph("Prediction Results", heading_style))
    prediction_data = [
        ["Diagnosis:", prediction.prediction_result],
        ["Confidence:", f"{prediction.confidence:.2%}"],
        ["Date:", prediction.created_at.strftime("%Y-%m-%d %H:%M:%S")]
    ]
    pred_table = Table(prediction_data, colWidths=[1.5*inch, 4*inch])
    pred_table.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, -1), 'Helvetica', 10),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F0F8FF')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey)
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Disease Information
    disease_key = None
    for key, info in DISEASE_INFO.items():
        if info['name'] == prediction.prediction_result:
            disease_key = key
            break
    
    if disease_key is not None:
        disease_info = DISEASE_INFO[disease_key]
        
        story.append(Paragraph("Condition Information", heading_style))
        story.append(Paragraph(f"<b>Description:</b> {disease_info['description']}", normal_style))
        story.append(Spacer(1, 0.1*inch))
        
        story.append(Paragraph("Treatment Recommendations", heading_style))
        story.append(Paragraph(f"<b>Treatment:</b> {disease_info['treatment']}", normal_style))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"<b>Medication:</b> {disease_info['medication']}", normal_style))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"<b>Diet:</b> {disease_info['diet']}", normal_style))
        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph(f"<b>Lifestyle:</b> {disease_info['lifestyle']}", normal_style))
        story.append(Spacer(1, 0.3*inch))
    
    # SHAP Plots Section
    story.append(Paragraph("Prediction Explanation Analysis", heading_style))
    story.append(Paragraph("The following SHAP (SHapley Additive exPlanations) plots show how each feature contributed to this prediction:", normal_style))
    story.append(Spacer(1, 0.2*inch))
    
    # Try to include SHAP plots
    try:
        # Parse input features to regenerate SHAP plots
        input_features = eval(prediction.input_data)
        input_df = pd.DataFrame([input_features], columns=FEATURE_NAMES)
        
        # Regenerate SHAP plots (similar to predict route)
        shap_plots = generate_shap_plots(input_df, prediction.prediction_result, session['user_id'])
        
        if shap_plots:
            # Waterfall Plot
            if os.path.exists(os.path.join(app.static_folder, shap_plots['waterfall_plot'])):
                story.append(Paragraph("Feature Impact Analysis", subheading_style))
                story.append(Paragraph("Waterfall plot showing how each feature moves the prediction from the base value:", normal_style))
                img_path = os.path.join(app.static_folder, shap_plots['waterfall_plot'])
                img = Image(img_path, width=6*inch, height=4*inch)
                story.append(img)
                story.append(Spacer(1, 0.2*inch))
            
            # Bar Plot
            if os.path.exists(os.path.join(app.static_folder, shap_plots['bar_plot'])):
                story.append(Paragraph("Feature Importance", subheading_style))
                story.append(Paragraph("Bar plot showing the overall impact of each feature on this prediction:", normal_style))
                img_path = os.path.join(app.static_folder, shap_plots['bar_plot'])
                img = Image(img_path, width=6*inch, height=4*inch)
                story.append(img)
                story.append(Spacer(1, 0.2*inch))
            
            # Decision Plot
            if os.path.exists(os.path.join(app.static_folder, shap_plots['decision_plot'])):
                story.append(Paragraph("Decision Process", subheading_style))
                story.append(Paragraph("Decision plot visualizing how features push the prediction toward different outcomes:", normal_style))
                img_path = os.path.join(app.static_folder, shap_plots['decision_plot'])
                img = Image(img_path, width=6*inch, height=3*inch)
                story.append(img)
                story.append(Spacer(1, 0.2*inch))
            
            # SHAP Interpretation Guide
            story.append(Paragraph("How to Interpret SHAP Plots", subheading_style))
            interpretation_text = """
            <b>Red features</b>: Increase the prediction probability<br/>
            <b>Blue features</b>: Decrease the prediction probability<br/>
            <b>Longer bars</b>: Indicate stronger influence on the prediction<br/>
            <b>Base value</b>: The average prediction across all samples<br/>
            <b>Feature values</b>: Show the actual input values for this prediction
            """
            story.append(Paragraph(interpretation_text, normal_style))
            story.append(Spacer(1, 0.3*inch))
            
    except Exception as e:
        print(f"Error including SHAP plots in PDF: {e}")
        story.append(Paragraph("SHAP analysis not available for this prediction.", normal_style))
        story.append(Spacer(1, 0.3*inch))
    
    # Input Parameters
    story.append(Paragraph("Input Parameters", heading_style))
    try:
        input_features = eval(prediction.input_data)
        feature_data = [["Parameter", "Value", "Description"]]
        
        for i, feature in enumerate(FEATURE_NAMES):
            if i < len(input_features):
                value = input_features[i]
                description = FEATURE_DESCRIPTIONS.get(feature, "No description available")
                feature_data.append([feature, str(value), description])
        
        feature_table = Table(feature_data, colWidths=[1.2*inch, 1*inch, 3.3*inch])
        feature_table.setStyle(TableStyle([
            ('FONT', (0, 0), (-1, -1), 'Helvetica', 8),
            ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 9),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2E86AB')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#F8F9FA')),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F0F8FF')])
        ]))
        story.append(feature_table)
    except:
        story.append(Paragraph("Unable to display input parameters", normal_style))
    
    # Disclaimer
    story.append(Spacer(1, 0.3*inch))
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.grey
    )
    story.append(Paragraph("<i>This report is generated by an AI system and should not be considered as medical advice. Please consult with healthcare professionals for proper diagnosis and treatment.</i>", disclaimer_style))
    
    # Build PDF
    doc.build(story)
    
    # Prepare response
    buffer.seek(0)
    filename = f"heart_disease_report_{user.username}_{prediction.created_at.strftime('%Y%m%d_%H%M%S')}.pdf"
    
    return buffer.getvalue(), 200, {
        'Content-Type': 'application/pdf',
        'Content-Disposition': f'attachment; filename={filename}'
    }
# Chatbot route
@app.route('/chat', methods=['POST'])
def chat():
    if 'user_id' not in session:
        return jsonify({'response': '🔒 Please login first to chat with the health assistant.'})
    
    user_message = request.json.get('message', '').strip()
    
    if not user_message:
        return jsonify({'response': 'Please enter a message.'})
    
    if len(user_message) < 2:
        return jsonify({'response': 'Please type a longer message (at least 2 characters).'})
    
    # Get response from chatbot
    response = get_chat_response(user_message)
    return jsonify({'response': response})
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        init_chatbot()
    app.run(debug=True, host='0.0.0.0', port=5000)
