import sqlite3
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import torch
import os

app = Flask(__name__)
app.secret_key = 'unmyeong'

DATABASE = 'database.db'

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            phone_number TEXT NOT NULL,
            password TEXT NOT NULL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            user_input TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

init_db()

DATA_PATH = "model/mining_dataset.csv"
MODEL_PATH = "model/hybrid_priority_model.pkl"
TFIDF_PATH = "model/tfidf_vectorizer.pkl"
SVD_PATH = "model/svd_transformer.pkl"

label_mapping = {
    0: 'Blocker',
    1: 'Critical',
    2: 'Major',
    3: 'Minor',
    4: 'Optional',
    5: 'Trivial'
}

print(" Loading LightGBM model and preprocessors...")
lgbm = joblib.load(MODEL_PATH)
tfidf = joblib.load(TFIDF_PATH)
svd = joblib.load(SVD_PATH)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please update the DATA_PATH variable.")

print(f" Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

label_col = "p_label" if "p_label" in df.columns else "priority"
if label_col not in df.columns:
    raise ValueError("Could not find label column (p_label or priority) in dataset!")

priors = df[label_col].value_counts(normalize=True).sort_index().values
print(f" Computed class priors: {priors}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f" Loading SentenceTransformer (device = {device})...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)


@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'error')

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        phone_number = request.form['phone_number']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        conn = get_db_connection()
        user_check = conn.execute(
            'SELECT * FROM users WHERE username = ? OR email = ?',
            (username, email)
        ).fetchone()

        if user_check:
            flash('Username or email already exists. Please choose a different one.', 'error')
            conn.close()
            return render_template('register.html')
        hashed_password = generate_password_hash(password)

        try:
            conn.execute(
                'INSERT INTO users (username, email, phone_number, password) VALUES (?, ?, ?, ?)',
                (username, email, phone_number, hashed_password)
            )
            conn.commit()
            flash('Registration successful! You can now log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('An error occurred during registration. Please try again.', 'error')
        finally:
            conn.close()

    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/home')
def home():
    if 'username' not in session:
        flash('Please log in to access the home page.', 'error')
        return redirect(url_for('login'))

    conn = get_db_connection()
    user = conn.execute(
        'SELECT username, email, phone_number FROM users WHERE username = ?',
        (session['username'],)
    ).fetchone()
    conn.close()

    return render_template('home.html', user=user)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    predicted_label = None
    adjusted_probs = None
    user_input = None

    if request.method == 'POST':
        if 'username' not in session:
            flash('Please login first to use prediction.', 'error')
            return redirect(url_for('login'))

        user_input = request.form['user_input'].lower().strip()
        if not user_input:
            flash('Please enter a valid description.', 'error')
            return redirect(url_for('predict'))

        tfidf_features = svd.transform(tfidf.transform([user_input]))
        embeddings = model.encode([user_input], batch_size=8, show_progress_bar=False, device=device)
        hybrid_features = np.hstack((tfidf_features, embeddings)).astype(np.float32)

        raw_probs = lgbm.predict_proba(hybrid_features)
        adjusted_probs = raw_probs / priors
        adjusted_probs = normalize(adjusted_probs, norm='l1')

        preds = np.argmax(adjusted_probs, axis=1)
        predicted_label = label_mapping.get(int(preds[0]), "Unknown")

        conn = get_db_connection()
        conn.execute(
            'INSERT INTO predictions (username, user_input, predicted_label) VALUES (?, ?, ?)',
            (session['username'], user_input, predicted_label)
        )
        conn.commit()
        conn.close()

        flash('Prediction completed successfully!', 'success')

    return render_template(
            'predict.html',
            prediction=predicted_label,
            user_input=user_input,
            probabilities=adjusted_probs[0].round(4).tolist() if adjusted_probs is not None else None,
            labels=list(label_mapping.values()),
            label_prob_pairs=list(zip(list(label_mapping.values()), adjusted_probs[0].round(4).tolist())) if adjusted_probs is not None else None
        )


@app.route('/history')
def history():
    if 'username' not in session:
        flash('Please login to view your history.', 'error')
        return redirect(url_for('login'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT user_input, predicted_label, timestamp FROM predictions WHERE username = ? ORDER BY timestamp DESC',
        (session['username'],)
    )
    predictions = cursor.fetchall()
    conn.close()

    return render_template('history.html', predictions=predictions)

@app.route('/analytics')
def analytics():
    if 'username' not in session:
        flash('Please login to view analytics.', 'error')
        return redirect(url_for('login'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'SELECT predicted_label, COUNT(*) as count FROM predictions WHERE username = ? GROUP BY predicted_label',
        (session['username'],)
    )
    data = cursor.fetchall()
    conn.close()

    labels = [row['predicted_label'] for row in data]
    counts = [row['count'] for row in data]

    return render_template('analytics.html', labels=labels, counts=counts)

@app.route('/datascience')
def datascience():
    return render_template('datascience.html')

@app.route('/exsisting')
def exsisting():
    return render_template('exsisting.html')

@app.route('/proposed')
def proposed():
    return render_template('proposed.html')

if __name__ == '__main__':
    app.run(debug=True)
