"""
test_app.py
-----------
Automated verification suite for the AI Project Topic Recommender System
(Data Alcott Systems - Task AI-SS-003).
"""

from app import app
from dataset import get_unique_domains, load_project_dataset
from recommender import ProjectTopicRecommender


def run_tests() -> None:
    df = load_project_dataset()
    assert len(df) >= 30, f"Expected >= 30 topics, got {len(df)}"
    domains = get_unique_domains(df)
    expected_domains = {
        "Artificial Intelligence",
        "Machine Learning",
        "Data Science",
        "Web Development",
        "Healthcare",
        "Agriculture",
        "Finance",
        "Cybersecurity",
        "Internet of Things",
        "Natural Language Processing",
    }
    assert expected_domains.issubset(set(domains)), "Missing required domains!"
    print(f"[PASS] Dataset verified: {len(df)} topics across {len(domains)} domains.")

    rec = ProjectTopicRecommender()
    print("[INFO] NLTK resource status:", rec.nltk_status)

    # Verify NLP preprocessing
    sample_raw = "Building Machine Learning & NLP Models for Healthcare!!!"
    cleaned = rec.preprocess_text(sample_raw)
    assert "machine" in cleaned and "learning" in cleaned and "!" not in cleaned
    print(f"[PASS] NLP Preprocessing verified: '{sample_raw}' -> '{cleaned}'")

    # Test multiple student profiles
    profiles = [
        {
            "student_name": "Aarav Sharma",
            "student_id": "DA-101",
            "department": "Computer Science",
            "skills": "Python, NLTK, Scikit-learn, Flask",
            "interests": "resume parsing, sentiment analysis, fake news, text classification",
            "experience_level": "Intermediate",
            "preferred_domain": "Natural Language Processing",
            "preferred_difficulty": "Intermediate",
            "tech_preferences": "Python, NLTK",
        },
        {
            "student_name": "Meera Patel",
            "student_id": "DA-102",
            "department": "Biomedical Engineering",
            "skills": "Python, TensorFlow, OpenCV, Flask",
            "interests": "chest x-ray pneumonia classification, clinical diagnosis, healthcare",
            "experience_level": "Advanced",
            "preferred_domain": "Healthcare",
            "preferred_difficulty": "Advanced",
            "tech_preferences": "TensorFlow, Keras",
        },
        {
            "student_name": "Karan Singh",
            "student_id": "DA-103",
            "department": "Electronics & IoT",
            "skills": "Python, MQTT, Arduino, Flask",
            "interests": "smart irrigation, soil moisture, greenhouse, smart energy, sensors",
            "experience_level": "Beginner",
            "preferred_domain": "Internet of Things",
            "preferred_difficulty": "Beginner",
            "tech_preferences": "MQTT, Python",
        },
        {
            "student_name": "Sneha Iyer",
            "student_id": "DA-104",
            "department": "FinTech & Analytics",
            "skills": "Python, Pandas, Scikit-learn, Matplotlib",
            "interests": "credit card fraud detection, loan default risk, stock sentiment",
            "experience_level": "Intermediate",
            "preferred_domain": "Finance",
            "preferred_difficulty": "Intermediate",
            "tech_preferences": "Pandas, Scikit-learn",
        },
    ]

    for p in profiles:
        res = rec.recommend(p, top_n=5)
        assert len(res["recommendations"]) == 5
        top = res["recommendations"][0]
        print(
            f"[PASS] Profile '{p['student_name']}' ({p['preferred_domain']}): "
            f"#1 '{top['title']}' [{top['domain']}] -> {top['match_percentage']}% match"
        )

    # Test filtering
    filtered = rec.recommend(profiles[0], top_n=5, difficulty_filter="Beginner")
    assert all(r["difficulty"] == "Beginner" for r in filtered["recommendations"])
    print(f"[PASS] Difficulty filter ('Beginner') returned {len(filtered['recommendations'])} matching topics.")

    # Test Matplotlib PNG generation
    png_sim = rec.render_similarity_chart(res["recommendations"])
    png_trend = rec.render_trending_domains_chart()
    png_cluster = rec.render_cluster_chart()
    for name, data in [("similarity", png_sim), ("trending", png_trend), ("clusters", png_cluster)]:
        assert data.startswith(b"\x89PNG"), f"Chart {name} did not produce valid PNG bytes!"
    print("[PASS] Matplotlib charts generated valid PNG images.")

    # Test all Flask routes
    client = app.test_client()
    for route in ["/", "/dashboard", "/profile", "/projects", "/about"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} returned {resp.status_code}"

    # Submit student profile via POST
    post_resp = client.post(
        "/profile",
        data={
            "student_name": "Test Student",
            "student_id": "DA-999",
            "department": "Computer Science",
            "skills": "Python, Scikit-learn, NLTK, Flask",
            "interests": "sentiment analysis, resume matching, nlp",
            "experience_level": "Intermediate",
            "preferred_domain": "Natural Language Processing",
            "preferred_difficulty": "Intermediate",
            "tech_preferences": "Python, NLTK",
        },
        follow_redirects=True,
    )
    assert post_resp.status_code == 200
    assert b"Personalized Project Recommendations" in post_resp.data

    # Test filtered recommendations, CSV download, feedback, and chart endpoints
    assert client.get("/recommendations?apply_filters=1&difficulty=Beginner&domain=All&top_n=5").status_code == 200
    csv_resp = client.get("/download_csv")
    assert csv_resp.status_code == 200
    assert b"Topic ID,Project Title" in csv_resp.data

    fb_resp = client.post(
        "/feedback",
        json={
            "topic_id": "TOP-037",
            "project_title": "AI Resume Parser & Job Description Matching Engine",
            "rating": "5/5 Highly Relevant",
            "comment": "Great match for my skills!",
        },
    )
    assert fb_resp.status_code == 200 and fb_resp.get_json()["ok"] is True

    for chart_ep in ["/chart/similarity", "/chart/trending", "/chart/clusters"]:
        c_resp = client.get(chart_ep)
        assert c_resp.status_code == 200 and c_resp.data.startswith(b"\x89PNG")

    assert client.get("/load_history/0", follow_redirects=True).status_code == 200
    assert client.post("/clear_history", follow_redirects=True).status_code == 200
    print("[PASS] All Flask routes, filters, CSV export, feedback, and charts verified!")


if __name__ == "__main__":
    run_tests()
