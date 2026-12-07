# Internship Project Report

**Project Title:** AI Project Topic Recommender  
**Internship Task ID:** AI-SS-003  
**Organization:** Data Alcott Systems  
**Domain:** Student Support & Internship Management NLP  

---

## 1. Abstract

Selecting a suitable capstone or internship project that aligns with a student's technical background, academic specialization, and career interests is often challenging and time-consuming. The **AI Project Topic Recommender** addresses this challenge by applying Natural Language Processing (NLP) and content-based filtering to match student profiles against a structured repository of 40 curated technical projects spanning 10 industry domains. Built using Python, Flask, Pandas, NumPy, NLTK, Scikit-learn, and Matplotlib, the system delivers ranked recommendations with interpretable Cosine Similarity percentages, multi-criteria filtering, K-Means topic clustering, and downloadable CSV reports without requiring an external database.

---

## 2. Problem Statement & Objectives

Students frequently struggle to bridge the gap between their existing programming skills and open-ended project ideas, leading to mismatched project difficulty or poorly scoped internships. The objectives of Task `AI-SS-003` were to:

1. Build a structured 40-topic dataset across 10 core domains (`Artificial Intelligence`, `Machine Learning`, `Data Science`, `Web Development`, `Healthcare`, `Agriculture`, `Finance`, `Cybersecurity`, `Internet of Things`, and `Natural Language Processing`).
2. Implement a complete NLTK preprocessing pipeline (lowercasing, regex cleaning, tokenization, stopword removal, and WordNet lemmatization).
3. Vectorize both project descriptions and dynamically entered student profiles using TF-IDF (`TfidfVectorizer`) and rank matches with Cosine Similarity.
4. Design a responsive Flask web application with interactive filters, topic clustering (`KMeans`), trending domain analytics, session recommendation history, user feedback, Matplotlib charts, and CSV export.

---

## 3. System Architecture & Methodology

The application follows a modular three-tier Python architecture:

- **Data Layer (`dataset.py`, `data/project_topics.csv`):**  
  Stores 40 project topics with seven attributes (`Topic ID`, `Project Title`, `Description`, `Domain`, `Technologies`, `Difficulty Level`, `Estimated Duration`). Uses Pandas DataFrames for fast in-memory loading and validation.
- **NLP & ML Engine (`recommender.py`):**  
  - *Text Preprocessing:* Converts text to lowercase, normalizes tech keywords (`scikit-learn`, `node.js`, `c++`), removes punctuation via regex, tokenizes with `nltk.word_tokenize`, filters English stopwords, and applies `WordNetLemmatizer`.
  - *Vectorization & Similarity:* Fits `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` on weighted project documents (title, domain, technologies, description, difficulty) and transforms newly entered student profiles into the same vector space to compute Cosine Similarity scores.
  - *Unsupervised Clustering & Analytics:* Groups topics into 5 semantic clusters using `KMeans` and projects vectors into 2D using `TruncatedSVD` for Matplotlib scatter visualization.
- **Web Presentation Layer (`app.py`, `templates/`, `static/`):**  
  Exposes Flask routes (`/`, `/dashboard`, `/profile`, `/recommendations`, `/projects`, `/about`, `/chart/<type>`, `/download_csv`, `/feedback`) styled with a responsive blue-purple gradient UI.

---

## 4. Implementation Results & Verification

An automated test suite (`test_app.py`) verified dataset integrity, NLP preprocessing, recommendation accuracy across four diverse student profiles, filter enforcement, Matplotlib PNG chart generation, CSV export, and all Flask endpoints:

| Student Profile | Preferred Domain | Top Recommended Topic | Match Score |
| :--- | :--- | :--- | :---: |
| Aarav Sharma (`Python, NLTK, Scikit-learn, Flask`) | Natural Language Processing | Fake News & Misinformation Credibility Classifier | `40.0%` |
| Meera Patel (`Python, TensorFlow, OpenCV, Flask`) | Healthcare | Chest X-Ray Pneumonia & Lung Abnormality Classifier | `54.2%` |
| Karan Singh (`Python, MQTT, Arduino, Flask`) | Internet of Things | Smart Home Energy Consumption Monitor & Anomaly Alert | `30.6%` |
| Sneha Iyer (`Python, Pandas, Scikit-learn, Matplotlib`) | Finance | Loan Default Risk & Credit Scoring Dashboard | `41.3%` |

All Flask routes returned HTTP `200`, Matplotlib endpoints generated valid PNG charts, difficulty/domain filters isolated matching candidates accurately, and CSV export produced structured downloadable reports.

---

## 5. Challenges & Solutions

- **Pandas Compatibility on Windows Python 3.14:** `pandas 3.1.2` encountered a Windows Application Control DLL block on `timezones.pyd`. Pinning `pandas>=2.2.0,<3.0.0` (`2.3.3` with `pytz`) resolved the issue cleanly.
- **Offline NLTK Robustness:** Added automatic corpus detection (`corpora/wordnet.zip` support) alongside safe tokenization/stopword fallbacks so preprocessing never crashes even in restricted environments.
- **Stateless Session Cookie Size:** Stored compact profile payloads in Flask `session` and recomputed rankings on demand rather than storing large description lists in browser cookies.

---

## 6. Conclusion & Future Enhancements

The **AI Project Topic Recommender** successfully fulfills all core and bonus requirements of Data Alcott Systems Internship Task `AI-SS-003`. Future enhancements could incorporate dense sentence embeddings (e.g., SBERT) for deeper semantic matching, faculty mentor assignment workflows, and multi-user persistent analytics storage.
