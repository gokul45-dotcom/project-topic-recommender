# AI Project Topic Recommender

**Internship Task ID:** `AI-SS-003`  
**Organization:** Data Alcott Systems  
**Domain:** Student Support & Internship Management NLP  

---

## 1. Project Overview

The **AI Project Topic Recommender** is a full-stack Python & NLP web application built with Flask that helps university students and interns discover capstone and internship project topics tailored to their skills, academic background, interests, experience level, and technology preferences.

Rather than relying on static lists or random suggestions, the system uses **NLTK text preprocessing**, **TF-IDF vectorization**, **Cosine Similarity**, and **K-Means topic clustering** to compute accurate match percentages across 40 curated project topics spanning 10 domains—without requiring any external database.

---

## 2. Objectives

- Collect structured student profiles (Name, Student ID, Department, Skills, Interests, Experience Level, Preferred Domain, Difficulty, and Technology Preferences).
- Maintain a curated CSV dataset (`data/project_topics.csv`) of 40 project topics across 10 major domains.
- Apply a full NLP preprocessing pipeline using NLTK (lowercasing, regex special-character removal, tokenization, stopword removal, WordNet lemmatization).
- Represent project topics and newly entered student profiles numerically using Scikit-learn's `TfidfVectorizer`.
- Rank and return Top-N (default Top 5) recommendations with Cosine Similarity match percentages.
- Provide interactive filtering (Difficulty, Domain, Technology), Matplotlib visualizations, K-Means topic clustering, trending domain analytics, session recommendation history, user feedback, and CSV export.

---

## 3. Technologies Used

- **Language:** Python 3
- **Web Framework:** Flask
- **Data Handling:** Pandas, NumPy, CSV
- **NLP & Machine Learning:** NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`), Scikit-learn (`TfidfVectorizer`, `cosine_similarity`, `KMeans`, `TruncatedSVD`)
- **Visualization:** Matplotlib
- **Frontend:** HTML5, CSS3 (Blue-Purple Gradient Responsive UI), JavaScript (Fetch API, dynamic chip helpers, progress bar animations)

---

## 4. Key Features

### Core Features
- **Student Profile Builder:** Captures academic and technical profile with clickable skill/interest suggestion chips and 3 quick-fill sample profiles.
- **40-Topic Multi-Domain Knowledge Base:** Covers Artificial Intelligence, Machine Learning, Data Science, Web Development, Healthcare, Agriculture, Finance, Cybersecurity, Internet of Things, and Natural Language Processing.
- **Real-Time NLP Recommendation Engine:** Works for any newly entered student profile, computing exact Cosine Similarity percentages and highlighting matched NLP keywords.
- **Multi-Criteria Filtering:** Filter recommendations by Difficulty (`Beginner`, `Intermediate`, `Advanced`), `Domain`, `Technology`, and `Top-N` count.
- **Explore All Projects:** Searchable, filterable catalog of all 40 project topics.

### Bonus Features
- **Project Topic Clustering:** Unsupervised K-Means clustering (`5` clusters) with auto-extracted TF-IDF keywords and a 2D `TruncatedSVD` scatter plot.
- **Trending Project Domains:** Combines domain demand index with live session query interest and renders a Matplotlib horizontal bar chart.
- **Session Recommendation History:** Stores evaluated student profiles during the browser session so students can reload past queries in one click.
- **User Feedback:** Inline rating and comment widget per recommended project (saved via AJAX to session & `data/feedback.csv`).
- **Recommendation Visualization:** Dynamic Matplotlib similarity bar chart for the active Top-N recommendations.
- **CSV Export:** One-click download of filtered recommendations with match percentages (`project_recommendations_<student_id>.csv`).

---

## 5. Algorithm Explanation

1. **Profile & Corpus Construction:**  
   - Each project topic combines weighted `Project Title`, `Domain`, `Technologies`, `Description`, and `Difficulty Level`.  
   - Each student profile combines weighted `Areas of Interest`, `Technical Skills`, `Preferred Domain`, `Technology Preferences`, `Academic Department`, and `Experience Level`.
2. **NLTK Preprocessing (`preprocess_text`):**  
   - Convert text to lowercase.
   - Normalize common tech tokens and strip special characters with regular expressions.
   - Tokenize with `nltk.tokenize.word_tokenize`.
   - Remove English stopwords (`nltk.corpus.stopwords`).
   - Lemmatize tokens using `WordNetLemmatizer`.
3. **TF-IDF Vectorization:**  
   - `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` builds a weighted unigram + bigram matrix over all 40 preprocessed project documents and transforms the student profile into the same vector space.
4. **Cosine Similarity Ranking:**  
   - Computes $\text{similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$ between the student vector $u$ and every topic vector $v$, multiplying by `100` to display percentage match scores.
5. **Filtering & Top-N Selection:**  
   - Sorts descending by similarity, applies any active Difficulty/Domain/Technology filters, and returns the Top-N results.

---

## 6. Folder Structure

```text
AI-Project-Topic-Recommender/
├── app.py                     # Flask web application and HTTP routes
├── recommender.py             # NLTK preprocessing, TF-IDF, Cosine Similarity, K-Means, Matplotlib charts
├── dataset.py                 # Curated 40-topic dataset builder and CSV loader
├── test_app.py                # Automated verification suite
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── INTERNSHIP_REPORT.md       # 1-2 page internship project report
├── data/
│   └── project_topics.csv     # 40 curated project topics across 10 domains
├── templates/
│   ├── base.html              # Shared responsive layout and navigation bar
│   ├── index.html             # Home page with hero, stats, and sample profiles
│   ├── dashboard.html         # Analytics dashboard (trending domains, clusters, history, feedback)
│   ├── profile.html           # Student profile form
│   ├── recommendations.html   # Top-N recommendations, filters, feedback, CSV export, chart
│   ├── projects.html          # Explore all 40 project topics
│   └── about.html             # Project & algorithm documentation page
└── static/
    ├── css/
    │   └── style.css          # Blue & purple gradient responsive stylesheet
    ├── js/
    │   └── script.js          # Skill chips, progress bar animation, AJAX feedback
    └── images/
        └── logo.svg           # Application icon
```

---

## 7. Installation & Execution (Windows PowerShell)

Open PowerShell inside the `AI-Project-Topic-Recommender` folder and run the following commands:

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install requirements
pip install -r requirements.txt

# 4. (Optional) Pre-download NLTK corpora
python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"

# 5. Run the Flask application
python app.py
```

Then open your browser and visit:

```text
http://127.0.0.1:5000
```

To run the automated test suite:

```powershell
python test_app.py
```

---

## 8. Sample Outputs

Verified outputs from `test_app.py`:

- **NLP Preprocessing:**  
  Input: `"Building Machine Learning & NLP Models for Healthcare!!!"`  
  Output: `"building machine learning nlp model healthcare"`
- **Sample Student Profile Evaluations:**
  - *Aarav Sharma* (`Natural Language Processing` | Skills: `Python, NLTK, Scikit-learn, Flask`):  
    `#1 Fake News & Misinformation Credibility Classifier [Natural Language Processing] -> 40.0% match`
  - *Meera Patel* (`Healthcare` | Skills: `Python, TensorFlow, OpenCV, Flask`):  
    `#1 Chest X-Ray Pneumonia & Lung Abnormality Classifier [Healthcare] -> 54.2% match`
  - *Karan Singh* (`Internet of Things` | Skills: `Python, MQTT, Arduino, Flask`):  
    `#1 Smart Home Energy Consumption Monitor & Anomaly Alert [Internet of Things] -> 30.6% match`
  - *Sneha Iyer* (`Finance` | Skills: `Python, Pandas, Scikit-learn, Matplotlib`):  
    `#1 Loan Default Risk & Credit Scoring Dashboard [Finance] -> 41.3% match`

---

## 9. Screenshots & Visualizations

Once running at `http://127.0.0.1:5000`, the application provides:

- **Home Page (`/`)**: Blue-purple gradient hero, KPI cards, quick-start student presets, and trending domains.
- **Student Profile (`/profile`)**: Profile builder with interactive skill/interest chips.
- **Recommendations (`/recommendations`)**: Ranked Top-N project cards with match progress bars, matched NLP terms, Matplotlib similarity bar chart (`/chart/similarity`), feedback bar, and CSV download.
- **Analytics Dashboard (`/dashboard`)**: Live Matplotlib charts for Trending Domains (`/chart/trending`) and K-Means 2D SVD Topic Clusters (`/chart/clusters`), plus session history and feedback tables.
- **Explore Projects (`/projects`)**: Full searchable catalog of all 40 project topics.

---

## 10. GitHub Upload Instructions

```powershell
# Inside AI-Project-Topic-Recommender/
git init
git add .
git commit -m "Implement AI Project Topic Recommender (Data Alcott Systems AI-SS-003)"
git branch -M main
git remote add origin https://github.com/<your-username>/AI-Project-Topic-Recommender.git
git push -u origin main
```
