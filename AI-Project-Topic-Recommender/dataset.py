"""
dataset.py
----------
Creates, stores, and loads the Project Topic Database for the
AI Project Topic Recommender System (Data Alcott Systems - Task AI-SS-003).

Contains 40 curated project topics spanning 10 domains:
- Artificial Intelligence
- Machine Learning
- Data Science
- Web Development
- Healthcare
- Agriculture
- Finance
- Cybersecurity
- Internet of Things
- Natural Language Processing
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "project_topics.csv"

REQUIRED_COLUMNS = [
    "Topic ID",
    "Project Title",
    "Description",
    "Domain",
    "Technologies",
    "Difficulty Level",
    "Estimated Duration",
]

PROJECT_TOPICS = [
    # 1. Artificial Intelligence (4 topics)
    {
        "Topic ID": "TOP-001",
        "Project Title": "Intelligent Academic Career & Path Advisor Agent",
        "Description": (
            "Build an AI-driven reasoning assistant that evaluates student coursework, "
            "aptitude, and career goals to recommend structured learning roadmaps, "
            "certifications, and project milestones using knowledge graphs and search heuristics."
        ),
        "Domain": "Artificial Intelligence",
        "Technologies": "Python, Flask, NetworkX, Scikit-learn, HTML, CSS, JavaScript",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-002",
        "Project Title": "Automated Exam Proctoring & Attention Monitoring System",
        "Description": (
            "Develop a computer vision and artificial intelligence system that detects "
            "face orientation, eye gaze, multiple faces, and anomalous head movements in "
            "real-time webcam feeds to assist online exam invigilation."
        ),
        "Domain": "Artificial Intelligence",
        "Technologies": "Python, OpenCV, MediaPipe, TensorFlow, Flask",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },
    {
        "Topic ID": "TOP-003",
        "Project Title": "Smart Tic-Tac-Toe & Chess Move Trainer with Minimax AI",
        "Description": (
            "Create an interactive web-based strategy game trainer powered by Minimax "
            "and Alpha-Beta pruning algorithms that explains optimal moves and adapts "
            "difficulty to help beginners understand AI search trees."
        ),
        "Domain": "Artificial Intelligence",
        "Technologies": "Python, Flask, JavaScript, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-004",
        "Project Title": "Autonomous Campus Navigation & Route Optimization Assistant",
        "Description": (
            "Design an AI pathfinding and scheduling assistant using A-star search and "
            "constraint satisfaction to guide students across large university campuses "
            "based on accessibility needs, class timings, and crowd density."
        ),
        "Domain": "Artificial Intelligence",
        "Technologies": "Python, NumPy, NetworkX, Flask, Leaflet.js",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },

    # 2. Machine Learning (4 topics)
    {
        "Topic ID": "TOP-005",
        "Project Title": "Student Academic Performance & Dropout Early Warning Predictor",
        "Description": (
            "Train supervised machine learning models such as Random Forest and XGBoost "
            "on attendance, assignment scores, and engagement logs to identify at-risk "
            "students early and recommend timely faculty mentorship."
        ),
        "Domain": "Machine Learning",
        "Technologies": "Python, Pandas, Scikit-learn, Matplotlib, Flask",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-006",
        "Project Title": "Personalized E-Learning Course Recommendation Engine",
        "Description": (
            "Implement a hybrid machine learning recommendation engine combining "
            "content-based filtering and collaborative matrix factorization to suggest "
            "online courses and tutorials matched to learner skill gaps."
        ),
        "Domain": "Machine Learning",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Flask",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-007",
        "Project Title": "Real-Time Traffic Sign & Pedestrian Detection Pipeline",
        "Description": (
            "Develop an end-to-end deep learning object detection pipeline using "
            "convolutional neural networks to classify traffic signs and detect "
            "pedestrians from dashcam video streams under varying weather conditions."
        ),
        "Domain": "Machine Learning",
        "Technologies": "Python, PyTorch, OpenCV, NumPy, Matplotlib",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },
    {
        "Topic ID": "TOP-008",
        "Project Title": "House Price & Rental Yield Prediction Web Application",
        "Description": (
            "Build a regression-based machine learning model utilizing feature "
            "engineering, gradient boosting, and cross-validation to estimate property "
            "valuations and rental returns with interactive neighborhood charts."
        ),
        "Domain": "Machine Learning",
        "Technologies": "Python, Pandas, Scikit-learn, Flask, Chart.js, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },

    # 3. Data Science (4 topics)
    {
        "Topic ID": "TOP-009",
        "Project Title": "Global Job Market & Tech Skill Demand Analytics Dashboard",
        "Description": (
            "Perform exploratory data analysis and trend forecasting on thousands of "
            "software and AI job postings to visualize emerging technical skills, salary "
            "distributions, and regional hiring demand for graduating students."
        ),
        "Domain": "Data Science",
        "Technologies": "Python, Pandas, NumPy, Matplotlib, Seaborn, Flask",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-010",
        "Project Title": "Customer Churn & Retention Cohort Analysis Platform",
        "Description": (
            "Analyze subscription user behavior with RFM segmentation, survival curves, "
            "and clustering algorithms to pinpoint retention bottlenecks and simulate "
            "targeted engagement campaigns."
        ),
        "Domain": "Data Science",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Matplotlib, Plotly",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-011",
        "Project Title": "Urban Air Quality & Pollution Hotspot Forecasting",
        "Description": (
            "Apply time-series decomposition, ARIMA, and spatial data visualization on "
            "multi-year environmental sensor datasets to forecast PM2.5 spikes and "
            "highlight high-risk urban zones."
        ),
        "Domain": "Data Science",
        "Technologies": "Python, Pandas, NumPy, Statsmodels, Matplotlib, Folium",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "8 Weeks",
    },
    {
        "Topic ID": "TOP-012",
        "Project Title": "Supply Chain Demand Forecasting & Inventory Optimizer",
        "Description": (
            "Design a large-scale data science pipeline integrating seasonal demand "
            "forecasting, safety stock optimization, and interactive KPI reporting to "
            "minimize warehouse stockouts and holding costs."
        ),
        "Domain": "Data Science",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Prophet, Matplotlib",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },

    # 4. Web Development (4 topics)
    {
        "Topic ID": "TOP-013",
        "Project Title": "Internship & Capstone Project Management Portal",
        "Description": (
            "Create a responsive full-stack web application enabling students, faculty "
            "mentors, and internship coordinators to submit proposals, track weekly "
            "milestones, review progress, and export evaluation reports."
        ),
        "Domain": "Web Development",
        "Technologies": "Python, Flask, HTML, CSS, JavaScript, Bootstrap",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-014",
        "Project Title": "Real-Time Collaborative Code & Markdown Study Workspace",
        "Description": (
            "Build a modern web platform with WebSockets allowing study groups to "
            "collaboratively edit notes, share code snippets with syntax highlighting, "
            "and manage sprint tasks in real time."
        ),
        "Domain": "Web Development",
        "Technologies": "JavaScript, Node.js, React, HTML, CSS, WebSockets",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "8 Weeks",
    },
    {
        "Topic ID": "TOP-015",
        "Project Title": "Accessible University Event Ticketing & Club Portal",
        "Description": (
            "Develop a WCAG-compliant web portal with responsive design, QR-code pass "
            "generation, event discovery filters, and automated email confirmations for "
            "campus clubs and workshops."
        ),
        "Domain": "Web Development",
        "Technologies": "Python, Flask, HTML, CSS, JavaScript, SQLite",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-016",
        "Project Title": "Microservices E-Commerce Storefront with Analytics Panel",
        "Description": (
            "Architect a scalable web storefront featuring RESTful APIs, shopping cart "
            "state management, role-based admin dashboards, order tracking, and real-time "
            "revenue analytics charts."
        ),
        "Domain": "Web Development",
        "Technologies": "React, Python, FastAPI, Docker, HTML, CSS, JavaScript",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },

    # 5. Healthcare (4 topics)
    {
        "Topic ID": "TOP-017",
        "Project Title": "Diabetes & Cardiovascular Risk Screening Assistant",
        "Description": (
            "Build a healthcare decision-support web app using logistic regression and "
            "random forest classifiers on clinical biomarkers like glucose, BMI, blood "
            "pressure, and age to estimate early disease risk."
        ),
        "Domain": "Healthcare",
        "Technologies": "Python, Pandas, Scikit-learn, Flask, Matplotlib, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-018",
        "Project Title": "Chest X-Ray Pneumonia & Lung Abnormality Classifier",
        "Description": (
            "Train a transfer-learning convolutional neural network with Grad-CAM "
            "explainability heatmaps to assist radiologists in screening chest X-ray "
            "images for pneumonia and pulmonary infections."
        ),
        "Domain": "Healthcare",
        "Technologies": "Python, TensorFlow, Keras, OpenCV, NumPy, Flask",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },
    {
        "Topic ID": "TOP-019",
        "Project Title": "Medication Adherence Reminder & Symptom Tracker App",
        "Description": (
            "Design a patient-centric healthcare web tool that schedules prescription "
            "dosages, logs daily symptoms, visualizes vital trends, and generates "
            "printable summaries for doctor consultations."
        ),
        "Domain": "Healthcare",
        "Technologies": "Python, Flask, HTML, CSS, JavaScript, Pandas, Matplotlib",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-020",
        "Project Title": "Mental Health Mood Journal & Stress Pattern Analyzer",
        "Description": (
            "Combine NLP sentiment analysis with sleep and activity tracking to help "
            "students monitor stress triggers, visualize emotional trends, and receive "
            "evidence-based wellness prompts."
        ),
        "Domain": "Healthcare",
        "Technologies": "Python, NLTK, Scikit-learn, Flask, JavaScript, Chart.js",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },

    # 6. Agriculture (4 topics)
    {
        "Topic ID": "TOP-021",
        "Project Title": "Crop Yield & Soil Nutrient Recommendation System",
        "Description": (
            "Develop a precision agriculture application that analyzes nitrogen, "
            "phosphorus, potassium, pH, rainfall, and temperature parameters using "
            "machine learning to recommend optimal crops and fertilizers."
        ),
        "Domain": "Agriculture",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Flask, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-022",
        "Project Title": "Plant Leaf Disease Detection Using Deep Learning",
        "Description": (
            "Create a computer vision diagnostic tool that identifies fungal and "
            "bacterial diseases in tomato, potato, and wheat leaf photos and suggests "
            "sustainable organic and chemical treatments."
        ),
        "Domain": "Agriculture",
        "Technologies": "Python, TensorFlow, OpenCV, NumPy, Flask",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "8 Weeks",
    },
    {
        "Topic ID": "TOP-023",
        "Project Title": "Smart Greenhouse Automated Irrigation & Climate Planner",
        "Description": (
            "Simulate and control soil moisture, humidity, and temperature thresholds "
            "using predictive analytics and sensor telemetry to conserve water and "
            "improve greenhouse crop health."
        ),
        "Domain": "Agriculture",
        "Technologies": "Python, Pandas, MQTT, Scikit-learn, Flask, JavaScript",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "7 Weeks",
    },
    {
        "Topic ID": "TOP-024",
        "Project Title": "Satellite NDVI Vegetation Health & Drought Monitor",
        "Description": (
            "Process multispectral agricultural imagery to compute vegetation indices, "
            "detect early drought stress across farmlands, and generate seasonal yield "
            "anomaly maps for agronomists."
        ),
        "Domain": "Agriculture",
        "Technologies": "Python, NumPy, Pandas, Rasterio, Matplotlib, Scikit-learn",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },

    # 7. Finance (4 topics)
    {
        "Topic ID": "TOP-025",
        "Project Title": "Credit Card Fraud & Anomalous Transaction Detector",
        "Description": (
            "Implement imbalanced classification techniques such as SMOTE, Isolation "
            "Forest, and Random Forest to flag fraudulent financial transactions in "
            "real time with low false-positive rates."
        ),
        "Domain": "Finance",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Matplotlib, Flask",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-026",
        "Project Title": "Personal Expense Categorizer & Smart Budget Advisor",
        "Description": (
            "Build a fintech web application that parses bank CSV statements, uses "
            "NLP text classification to categorize expenses automatically, and forecasts "
            "monthly savings targets."
        ),
        "Domain": "Finance",
        "Technologies": "Python, Pandas, NLTK, Scikit-learn, Flask, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-027",
        "Project Title": "Stock Market Sentiment & Portfolio Risk Analyzer",
        "Description": (
            "Combine financial news sentiment scoring with Modern Portfolio Theory "
            "optimization and Sharpe ratio metrics to evaluate equity diversification "
            "and volatility risk."
        ),
        "Domain": "Finance",
        "Technologies": "Python, Pandas, NumPy, NLTK, Matplotlib, yfinance",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "9 Weeks",
    },
    {
        "Topic ID": "TOP-028",
        "Project Title": "Loan Default Risk & Credit Scoring Dashboard",
        "Description": (
            "Develop an explainable machine learning scoring platform that evaluates "
            "applicant credit history, debt-to-income ratio, and employment stability "
            "to predict loan default probability."
        ),
        "Domain": "Finance",
        "Technologies": "Python, Pandas, Scikit-learn, SHAP, Flask, Matplotlib",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "7 Weeks",
    },

    # 8. Cybersecurity (4 topics)
    {
        "Topic ID": "TOP-029",
        "Project Title": "Phishing URL & Malicious Email Detection System",
        "Description": (
            "Extract lexical, domain, and NLP text features from suspicious URLs and "
            "emails to classify phishing attempts accurately and alert users via a "
            "clean browser-ready API."
        ),
        "Domain": "Cybersecurity",
        "Technologies": "Python, Scikit-learn, NLTK, Pandas, Flask, JavaScript",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-030",
        "Project Title": "Network Intrusion Detection System (NIDS) with ML",
        "Description": (
            "Analyze packet flow statistics from benchmark cybersecurity datasets to "
            "detect DDoS attacks, port scans, and unauthorized network intrusions "
            "using ensemble classifiers and anomaly detection."
        ),
        "Domain": "Cybersecurity",
        "Technologies": "Python, Pandas, NumPy, Scikit-learn, Matplotlib, Flask",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "8 Weeks",
    },
    {
        "Topic ID": "TOP-031",
        "Project Title": "Password Strength Auditor & Credential Breach Checker",
        "Description": (
            "Create a security utility evaluating password entropy, dictionary "
            "patterns, and k-anonymity hash lookups while educating users on multi-factor "
            "authentication best practices."
        ),
        "Domain": "Cybersecurity",
        "Technologies": "Python, Flask, JavaScript, HTML, CSS, Hashlib",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },
    {
        "Topic ID": "TOP-032",
        "Project Title": "Web Application Vulnerability Scanner & Log Forensics Tool",
        "Description": (
            "Build an automated security auditing dashboard that parses server access "
            "logs for SQL injection or XSS signatures and highlights suspicious IP "
            "traffic patterns."
        ),
        "Domain": "Cybersecurity",
        "Technologies": "Python, Regex, Pandas, Scikit-learn, Flask, Matplotlib",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "9 Weeks",
    },

    # 9. Internet of Things (4 topics)
    {
        "Topic ID": "TOP-033",
        "Project Title": "Smart Home Energy Consumption Monitor & Anomaly Alert",
        "Description": (
            "Ingest simulated or live smart meter telemetry over MQTT to track "
            "appliance power usage, detect abnormal energy spikes, and recommend "
            "off-peak cost-saving schedules."
        ),
        "Domain": "Internet of Things",
        "Technologies": "Python, MQTT, Pandas, Scikit-learn, Flask, Chart.js",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-034",
        "Project Title": "IoT Cold-Chain Vaccine & Perishable Goods Tracker",
        "Description": (
            "Design an IoT monitoring dashboard that tracks temperature and humidity "
            "sensor streams during medical or food transit and triggers instant "
            "threshold breach alerts."
        ),
        "Domain": "Internet of Things",
        "Technologies": "Python, Flask, MQTT, Raspberry Pi, JavaScript, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-035",
        "Project Title": "Predictive Industrial Motor Maintenance Using Vibration Data",
        "Description": (
            "Apply Fast Fourier Transform (FFT) signal processing and machine learning "
            "on accelerometer sensor streams from IoT edge nodes to forecast bearing "
            "wear and prevent unplanned factory downtime."
        ),
        "Domain": "Internet of Things",
        "Technologies": "Python, NumPy, SciPy, Scikit-learn, Matplotlib, Flask",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "10 Weeks",
    },
    {
        "Topic ID": "TOP-036",
        "Project Title": "Smart Campus Parking Availability & Occupancy System",
        "Description": (
            "Build an IoT-enabled parking management portal combining ultrasonic sensor "
            "status feeds, live occupancy maps, and historical peak-hour analytics for "
            "commuters."
        ),
        "Domain": "Internet of Things",
        "Technologies": "Python, Arduino, MQTT, Flask, JavaScript, HTML, CSS",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "4 Weeks",
    },

    # 10. Natural Language Processing (4 topics)
    {
        "Topic ID": "TOP-037",
        "Project Title": "AI Resume Parser & Job Description Matching Engine",
        "Description": (
            "Use NLP tokenization, named entity recognition, TF-IDF vectorization, and "
            "cosine similarity to extract candidate skills from resumes and rank "
            "suitability against internship job descriptions."
        ),
        "Domain": "Natural Language Processing",
        "Technologies": "Python, NLTK, Scikit-learn, Pandas, Flask, HTML, CSS",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-038",
        "Project Title": "Customer Review Sentiment & Aspect Extraction Dashboard",
        "Description": (
            "Analyze product reviews using text preprocessing, lemmatization, TF-IDF, "
            "and sentiment classification to surface positive/negative themes and "
            "visual aspect summaries."
        ),
        "Domain": "Natural Language Processing",
        "Technologies": "Python, NLTK, Scikit-learn, Pandas, Matplotlib, Flask",
        "Difficulty Level": "Beginner",
        "Estimated Duration": "5 Weeks",
    },
    {
        "Topic ID": "TOP-039",
        "Project Title": "Fake News & Misinformation Credibility Classifier",
        "Description": (
            "Develop an NLP verification system utilizing n-gram TF-IDF features, "
            "Passive-Aggressive and Logistic Regression models, and linguistic cues to "
            "flag potentially misleading news articles."
        ),
        "Domain": "Natural Language Processing",
        "Technologies": "Python, NLTK, Scikit-learn, Pandas, Flask, JavaScript",
        "Difficulty Level": "Intermediate",
        "Estimated Duration": "6 Weeks",
    },
    {
        "Topic ID": "TOP-040",
        "Project Title": "Multi-Document Academic Paper Summarizer & Topic Modeler",
        "Description": (
            "Build an NLP research assistant combining extractive TextRank "
            "summarization, Latent Dirichlet Allocation topic modeling, and keyword "
            "clustering to condense lengthy scientific PDFs."
        ),
        "Domain": "Natural Language Processing",
        "Technologies": "Python, NLTK, Scikit-learn, Gensim, PyPDF2, Flask",
        "Difficulty Level": "Advanced",
        "Estimated Duration": "9 Weeks",
    },
]


def create_project_dataset(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """Create the project topics DataFrame and save it to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(PROJECT_TOPICS, columns=REQUIRED_COLUMNS)
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return df


def load_project_dataset(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """
    Load the project topics CSV into a Pandas DataFrame.
    Automatically generates the dataset if the CSV is missing or empty.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return create_project_dataset(csv_path)

    df = pd.read_csv(csv_path, encoding="utf-8")
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols or df.empty:
        return create_project_dataset(csv_path)

    # Clean whitespace and ensure string types for text fields
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def get_unique_domains(df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique project domains."""
    return sorted(df["Domain"].dropna().unique().tolist())


def get_unique_difficulties() -> list[str]:
    """Return canonical difficulty levels in progressive order."""
    return ["Beginner", "Intermediate", "Advanced"]


def get_unique_technologies(df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique technologies extracted from the dataset."""
    tech_set: set[str] = set()
    for tech_str in df["Technologies"].dropna():
        for item in str(tech_str).split(","):
            cleaned = item.strip()
            if cleaned:
                tech_set.add(cleaned)
    return sorted(tech_set, key=lambda x: x.lower())


if __name__ == "__main__":
    dataframe = create_project_dataset()
    print(f"Generated {len(dataframe)} project topics at: {CSV_PATH}")
    print("Domains covered:", get_unique_domains(dataframe))
