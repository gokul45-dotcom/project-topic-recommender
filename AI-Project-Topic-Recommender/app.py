"""
app.py
------
Flask Web Application for the AI Project Topic Recommender System
(Data Alcott Systems - Internship Task ID: AI-SS-003).

Provides routes for:
- Home Page (/)
- Analytics & Session Dashboard (/dashboard)
- Student Profile Input & Sample Presets (/profile)
- Top-N Recommendations & Filtering (/recommendations)
- Explore All Projects (/projects)
- About Project & Algorithm (/about)
- Matplotlib Chart Endpoints (/chart/<chart_type>)
- CSV Export (/download_csv)
- User Feedback (/feedback)
"""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from dataset import (
    DATA_DIR,
    get_unique_difficulties,
    get_unique_domains,
    get_unique_technologies,
)
from recommender import ProjectTopicRecommender

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "data-alcott-ai-ss-003-secret-key")

FEEDBACK_CSV = DATA_DIR / "feedback.csv"

# Initialize the NLP & TF-IDF Recommendation Engine once on startup
recommender = ProjectTopicRecommender(n_clusters=5)

SAMPLE_STUDENTS: list[dict[str, str]] = [
    {
        "label": "NLP & AI Enthusiast",
        "student_name": "Aarav Sharma",
        "student_id": "DA-2026-101",
        "department": "Computer Science & Engineering",
        "skills": "Python, NLTK, Scikit-learn, Flask, Pandas",
        "interests": "chatbots, text classification, sentiment analysis, resume matching",
        "experience_level": "Intermediate",
        "preferred_domain": "Natural Language Processing",
        "preferred_difficulty": "Intermediate",
        "tech_preferences": "Python, NLTK, Scikit-learn",
    },
    {
        "label": "Healthcare ML Beginner",
        "student_name": "Priya Nair",
        "student_id": "DA-2026-102",
        "department": "Data Science & AI",
        "skills": "Python, Pandas, Matplotlib, Scikit-learn, HTML, CSS",
        "interests": "disease risk prediction, medical analytics, patient tracking, healthcare",
        "experience_level": "Beginner",
        "preferred_domain": "Healthcare",
        "preferred_difficulty": "Beginner",
        "tech_preferences": "Python, Pandas, Flask",
    },
    {
        "label": "Cybersecurity & Network Analyst",
        "student_name": "Rohan Verma",
        "student_id": "DA-2026-103",
        "department": "Information Technology",
        "skills": "Python, NumPy, Scikit-learn, Regex, Flask, JavaScript",
        "interests": "phishing detection, intrusion detection, network security, anomaly detection",
        "experience_level": "Intermediate",
        "preferred_domain": "Cybersecurity",
        "preferred_difficulty": "Intermediate",
        "tech_preferences": "Python, Scikit-learn",
    },
]


def _get_common_context() -> dict[str, Any]:
    """Provide shared dropdown options and metadata for templates."""
    df = recommender.df
    return {
        "domains": get_unique_domains(df),
        "difficulties": get_unique_difficulties(),
        "technologies": get_unique_technologies(df),
        "total_topics": len(df),
        "total_domains": len(get_unique_domains(df)),
        "total_clusters": len(recommender.cluster_labels_map),
    }


def _save_feedback_to_csv(entry: dict[str, Any]) -> None:
    """Persist feedback rows to a lightweight CSV file (no database required)."""
    FEEDBACK_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FEEDBACK_CSV.exists() and FEEDBACK_CSV.stat().st_size > 0
    fieldnames = ["timestamp", "student_name", "topic_id", "project_title", "rating", "comment"]
    with FEEDBACK_CSV.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: entry.get(k, "") for k in fieldnames})


def _load_recent_feedback(limit: int = 10) -> list[dict[str, Any]]:
    """Combine session feedback and persisted CSV feedback."""
    session_fb = session.get("feedback_list", [])
    if session_fb:
        return list(reversed(session_fb))[:limit]

    if not FEEDBACK_CSV.exists():
        return []
    rows: list[dict[str, Any]] = []
    with FEEDBACK_CSV.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
    return list(reversed(rows))[:limit]


@app.route("/")
def index():
    """Home page introducing the AI Project Topic Recommender."""
    ctx = _get_common_context()
    trending = recommender.get_trending_domains(session.get("domain_hits"))
    return render_template(
        "index.html",
        **ctx,
        trending=trending[:6],
        sample_students=SAMPLE_STUDENTS,
        active_page="home",
    )


@app.route("/dashboard")
def dashboard():
    """Interactive analytics and session overview dashboard."""
    ctx = _get_common_context()
    domain_hits = session.get("domain_hits", {})
    trending = recommender.get_trending_domains(domain_hits)
    clusters = recommender.get_cluster_summary()
    history = session.get("history", [])
    feedback_list = _load_recent_feedback(limit=8)

    return render_template(
        "dashboard.html",
        **ctx,
        trending=trending,
        clusters=clusters,
        history=history,
        feedback_list=feedback_list,
        current_profile=session.get("current_profile"),
        active_page="dashboard",
    )


@app.route("/profile", methods=["GET", "POST"])
def profile():
    """Student Profile form page."""
    ctx = _get_common_context()

    if request.method == "POST":
        student_name = request.form.get("student_name", "").strip()
        student_id = request.form.get("student_id", "").strip()
        department = request.form.get("department", "").strip()
        skills = request.form.get("skills", "").strip()
        interests = request.form.get("interests", "").strip()
        experience_level = request.form.get("experience_level", "Beginner").strip()
        preferred_domain = request.form.get("preferred_domain", "All").strip()
        preferred_difficulty = request.form.get("preferred_difficulty", "All").strip()
        tech_preferences = request.form.get("tech_preferences", "").strip()

        # Input validation
        errors: list[str] = []
        if not student_name:
            errors.append("Student Name is required.")
        if not student_id:
            errors.append("Student ID is required.")
        if not department:
            errors.append("Academic Department is required.")
        if not skills and not interests:
            errors.append("Please enter your Technical Skills or Areas of Interest.")

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template(
                "profile.html",
                **ctx,
                form_data=request.form,
                sample_students=SAMPLE_STUDENTS,
                active_page="profile",
            )

        student_profile = {
            "student_name": student_name,
            "student_id": student_id,
            "department": department,
            "skills": skills,
            "interests": interests,
            "experience_level": experience_level,
            "preferred_domain": "" if preferred_domain == "All" else preferred_domain,
            "preferred_difficulty": "" if preferred_difficulty == "All" else preferred_difficulty,
            "tech_preferences": tech_preferences,
        }

        difficulty_filter = preferred_difficulty if preferred_difficulty in get_unique_difficulties() else "All"
        domain_filter = preferred_domain if preferred_domain in ctx["domains"] else "All"
        # Start recommendations with unfiltered global or user-selected filters?
        # Keep initial filter as "All" unless the user explicitly picked a strict filter,
        # OR let user see best matches first and refine via filter controls on Recommendations page.
        # Wait: Section 5 states: "8. Display the top 5 recommendations. 9. Apply difficulty and domain filters."
        # Passing preferred_domain as query weighting while defaulting view filters to "All" ensures
        # the student always gets 5 strong results immediately and can narrow with the Filter bar!
        session["current_profile"] = student_profile
        session["current_filters"] = {
            "difficulty": "All",
            "domain": "All",
            "technology": "",
            "top_n": 5,
        }

        # Run recommender once to log session history & domain interest
        result = recommender.recommend(student_profile, top_n=5)
        if result["recommendations"]:
            top_rec = result["recommendations"][0]
            history = session.get("history", [])
            history_item = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "profile": student_profile,
                "top_title": top_rec["title"],
                "top_domain": top_rec["domain"],
                "top_match": top_rec["match_percentage"],
            }
            history.insert(0, history_item)
            session["history"] = history[:10]

            domain_hits = session.get("domain_hits", {})
            target_domain = student_profile["preferred_domain"] or top_rec["domain"]
            if target_domain:
                domain_hits[target_domain] = domain_hits.get(target_domain, 0) + 1
            session["domain_hits"] = domain_hits

        session.modified = True
        flash(f"Generated personalized recommendations for {student_name}!", "success")
        return redirect(url_for("recommendations"))

    # Handle optional sample preset query param (?sample=0..2)
    sample_idx = request.args.get("sample", type=int)
    prefill = session.get("current_profile") or {}
    if sample_idx is not None and 0 <= sample_idx < len(SAMPLE_STUDENTS):
        prefill = SAMPLE_STUDENTS[sample_idx]

    return render_template(
        "profile.html",
        **ctx,
        form_data=prefill,
        sample_students=SAMPLE_STUDENTS,
        active_page="profile",
    )


@app.route("/recommendations", methods=["GET", "POST"])
def recommendations():
    """Display Top-N recommendations with filtering, charts, feedback, and CSV export."""
    ctx = _get_common_context()
    student_profile = session.get("current_profile")

    if not student_profile:
        flash("Please complete your Student Profile first to receive AI recommendations.", "info")
        return redirect(url_for("profile"))

    filters = session.get(
        "current_filters",
        {"difficulty": "All", "domain": "All", "technology": "", "top_n": 5},
    )

    # Allow filter updates via GET query parameters or POST form
    if request.args.get("apply_filters") or request.method == "POST":
        difficulty = request.values.get("difficulty", "All").strip()
        domain = request.values.get("domain", "All").strip()
        technology = request.values.get("technology", "").strip()
        try:
            top_n = int(request.values.get("top_n", 5))
            top_n = max(1, min(15, top_n))
        except ValueError:
            top_n = 5

        filters = {
            "difficulty": difficulty,
            "domain": domain,
            "technology": technology,
            "top_n": top_n,
        }
        session["current_filters"] = filters
        session.modified = True

    result = recommender.recommend(
        profile=student_profile,
        top_n=filters["top_n"],
        difficulty_filter=filters["difficulty"],
        domain_filter=filters["domain"],
        tech_filter=filters["technology"],
    )

    feedback_map = {
        fb["topic_id"]: fb
        for fb in session.get("feedback_list", [])
        if fb.get("topic_id")
    }

    return render_template(
        "recommendations.html",
        **ctx,
        student_profile=student_profile,
        filters=filters,
        recommendations=result["recommendations"],
        processed_profile=result["processed_profile"],
        filtered_candidates=result["filtered_candidates"],
        total_candidates=result["total_candidates"],
        feedback_map=feedback_map,
        history=session.get("history", []),
        active_page="recommendations",
    )


@app.route("/projects")
def projects():
    """Explore all 40 project topics with search and multi-criteria filters."""
    ctx = _get_common_context()
    domain = request.args.get("domain", "All").strip()
    difficulty = request.args.get("difficulty", "All").strip()
    technology = request.args.get("technology", "").strip()
    search_query = request.args.get("q", "").strip()

    filtered_projects = recommender.get_all_projects(
        domain=domain,
        difficulty=difficulty,
        technology=technology,
        search_query=search_query,
    )

    return render_template(
        "projects.html",
        **ctx,
        projects=filtered_projects,
        selected_domain=domain,
        selected_difficulty=difficulty,
        selected_technology=technology,
        search_query=search_query,
        active_page="projects",
    )


@app.route("/about")
def about():
    """About Project page explaining Data Alcott Systems Task AI-SS-003 and NLP architecture."""
    ctx = _get_common_context()
    return render_template("about.html", **ctx, active_page="about")


@app.route("/feedback", methods=["POST"])
def submit_feedback():
    """Record user feedback for a recommended project topic."""
    is_json = request.is_json
    payload = request.get_json(silent=True) if is_json else request.form

    topic_id = str(payload.get("topic_id", "")).strip()
    project_title = str(payload.get("project_title", "")).strip()
    rating = str(payload.get("rating", "")).strip()
    comment = str(payload.get("comment", "")).strip()

    if not topic_id or not rating:
        if is_json:
            return jsonify({"ok": False, "error": "Topic ID and rating are required."}), 400
        flash("Please select a rating before submitting feedback.", "error")
        return redirect(url_for("recommendations"))

    current_profile = session.get("current_profile", {})
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "student_name": current_profile.get("student_name", "Anonymous Student"),
        "topic_id": topic_id,
        "project_title": project_title,
        "rating": rating,
        "comment": comment,
    }

    fb_list = session.get("feedback_list", [])
    fb_list = [fb for fb in fb_list if fb.get("topic_id") != topic_id]
    fb_list.append(entry)
    session["feedback_list"] = fb_list[-20:]
    session.modified = True

    _save_feedback_to_csv(entry)

    if is_json:
        return jsonify({"ok": True, "entry": entry})
    flash(f"Thank you! Feedback saved for {project_title or topic_id}.", "success")
    return redirect(url_for("recommendations"))


@app.route("/download_csv")
def download_csv():
    """Export current filtered recommendations as a downloadable CSV file."""
    student_profile = session.get("current_profile")
    if not student_profile:
        flash("Generate recommendations first before downloading CSV.", "info")
        return redirect(url_for("profile"))

    filters = session.get(
        "current_filters",
        {"difficulty": "All", "domain": "All", "technology": "", "top_n": 5},
    )
    result = recommender.recommend(
        profile=student_profile,
        top_n=filters["top_n"],
        difficulty_filter=filters["difficulty"],
        domain_filter=filters["domain"],
        tech_filter=filters["technology"],
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Rank",
        "Student Name",
        "Student ID",
        "Topic ID",
        "Project Title",
        "Domain",
        "Difficulty Level",
        "Estimated Duration",
        "Technologies",
        "Match Percentage (%)",
        "Matched Keywords",
        "Cluster",
        "Description",
    ])

    for rec in result["recommendations"]:
        writer.writerow([
            rec["rank"],
            student_profile.get("student_name", ""),
            student_profile.get("student_id", ""),
            rec["topic_id"],
            rec["title"],
            rec["domain"],
            rec["difficulty"],
            rec["duration"],
            rec["technologies"],
            f"{rec['match_percentage']:.1f}%",
            rec["matched_keywords"],
            rec["cluster_label"],
            rec["description"],
        ])

    csv_bytes = output.getvalue().encode("utf-8")
    safe_id = (student_profile.get("student_id") or "student").replace(" ", "_")
    filename = f"project_recommendations_{safe_id}.csv"
    return Response(
        csv_bytes,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/load_history/<int:idx>")
def load_history(idx: int):
    """Restore a student profile from session history and display its recommendations."""
    history = session.get("history", [])
    if 0 <= idx < len(history):
        session["current_profile"] = history[idx]["profile"]
        session["current_filters"] = {
            "difficulty": "All",
            "domain": "All",
            "technology": "",
            "top_n": 5,
        }
        session.modified = True
        flash("Loaded profile from session history.", "success")
        return redirect(url_for("recommendations"))
    flash("Selected history entry was not found.", "error")
    return redirect(url_for("dashboard"))


@app.route("/clear_history", methods=["POST"])
def clear_history():
    """Clear recommendation history stored in the current browser session."""
    session["history"] = []
    session["domain_hits"] = {}
    session.modified = True
    flash("Session recommendation history cleared.", "info")
    return redirect(url_for("dashboard"))


@app.route("/chart/<chart_type>")
def chart_image(chart_type: str):
    """Serve dynamically generated Matplotlib PNG charts."""
    if chart_type == "similarity":
        student_profile = session.get("current_profile")
        if student_profile:
            filters = session.get(
                "current_filters",
                {"difficulty": "All", "domain": "All", "technology": "", "top_n": 5},
            )
            result = recommender.recommend(
                profile=student_profile,
                top_n=filters["top_n"],
                difficulty_filter=filters["difficulty"],
                domain_filter=filters["domain"],
                tech_filter=filters["technology"],
            )
            recs = result["recommendations"]
        else:
            recs = []
        img_bytes = recommender.render_similarity_chart(recs)
    elif chart_type == "trending":
        img_bytes = recommender.render_trending_domains_chart(session.get("domain_hits"))
    elif chart_type == "clusters":
        img_bytes = recommender.render_cluster_chart()
    else:
        return Response("Unknown chart type", status=404)

    return Response(
        img_bytes,
        mimetype="image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.errorhandler(404)
def page_not_found(_error):
    """Graceful 404 page so users never hit a blank or raw error screen."""
    ctx = _get_common_context()
    return render_template("index.html", **ctx, trending=[], sample_students=SAMPLE_STUDENTS, active_page="home"), 404


@app.errorhandler(500)
def internal_error(_error):
    """Graceful 500 error redirect with user-friendly message."""
    flash("An unexpected error occurred while processing your request. Please try again.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
