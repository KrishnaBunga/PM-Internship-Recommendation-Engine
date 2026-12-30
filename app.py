import webbrowser
import threading
"""
app.py — Flask REST API for PM Internship ML Recommendation Engine
==================================================================
Endpoints:
  GET  /              → Serve the frontend HTML
  POST /api/recommend → Accept candidate profile, return ML recommendations
  GET  /api/health    → Health check
  GET  /api/internships → List all internships

Run:
    python app.py
Then open: http://localhost:5000
"""

import os
import sys
import json
import pickle
import logging
from flask import Flask, request, jsonify, send_from_directory

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_model import recommend, load_model, train_model, candidate_to_vector
from internships import INTERNSHIPS

# ─── Setup ───────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static")
app.config["JSON_SORT_KEYS"] = False

# ─── Load or Train Model ─────────────────────
MODEL_PATH = "models/recommendation_model.pkl"
artifacts = None

def get_artifacts():
    global artifacts
    if artifacts is None:
        if os.path.exists(MODEL_PATH):
            logger.info("Loading pre-trained model from disk...")
            artifacts = load_model(MODEL_PATH)
        else:
            logger.info("No saved model found. Training now (this takes ~10 seconds)...")
            artifacts = train_model()
        logger.info("Model ready ✅")
    return artifacts


# ─── CORS Headers (manual, no flask-cors needed) ─────
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.route("/api/recommend", methods=["OPTIONS"])
def options_recommend():
    return "", 200


# ─── ROUTES ──────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend"""
    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


@app.route("/api/health")
def health():
    """Health check endpoint"""
    model_loaded = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "ok",
        "model_loaded": model_loaded,
        "internships_count": len(INTERNSHIPS)
    })


@app.route("/api/internships")
def list_internships():
    """Return all internship listings"""
    safe = []
    for i in INTERNSHIPS:
        safe.append({
            "id": i["id"],
            "title": i["title"],
            "company": i["company"],
            "icon": i["icon"],
            "location_city": i["location_city"],
            "location_type": i["location_type"],
            "duration": i["duration"],
            "salary": i["salary"],
            "openings": i["openings"],
            "description": i["description"],
            "perks": i["perks"],
            "sectors": i["sectors"],
        })
    return jsonify({"internships": safe, "count": len(safe)})


@app.route("/api/recommend", methods=["POST"])
def recommend_endpoint():
    """
    Accept a candidate profile and return ML-powered internship recommendations.
    
    Request body (JSON):
    {
        "name": "Rahul Kumar",
        "education": "ITI",          // 10th | 12th | ITI | Diploma | Graduate | PostGraduate
        "field": "Engineering",       // field of study
        "skills": ["Electrical Work", "Teamwork"],
        "interests": ["Energy & Power", "Manufacturing"],
        "location": "Small City",     // Big City | Small City | Village/Rural | Work from Home | Anywhere
        "state": "Maharashtra",
        "top_n": 5                    // optional, default 5
    }
    
    Response:
    {
        "success": true,
        "candidate": { ... },
        "recommendations": [
            {
                "rank": 1,
                "title": "...",
                "company": "...",
                "match_pct": 87,
                "ml_probability": 0.823,
                "cosine_similarity": 0.712,
                "final_score": 0.784,
                "match_reason": "...",
                "skill_matches": [...],
                "interest_matches": [...],
                ...
            },
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "Request body must be JSON"}), 400

        # Validate required fields
        required = ["education"]
        for field in required:
            if field not in data:
                return jsonify({"success": False, "error": f"Missing field: {field}"}), 400

        # Build candidate profile
        candidate = {
            "name": data.get("name", "Candidate"),
            "education": data.get("education", "10th"),
            "field": data.get("field", ""),
            "skills": data.get("skills", []),
            "interests": data.get("interests", []),
            "location": data.get("location", "Anywhere"),
            "state": data.get("state", ""),
        }
        top_n = min(int(data.get("top_n", 5)), 10)

        logger.info(f"Recommendation request: {candidate['name']} | edu={candidate['education']} | skills={candidate['skills']} | interests={candidate['interests']}")

        # Get ML recommendations
        arts = get_artifacts()
        recommendations = recommend(candidate, arts, top_n=top_n)

        # Clean up response (remove internal keys not needed by frontend)
        result_list = []
        for rank, rec in enumerate(recommendations, 1):
            result_list.append({
                "rank": rank,
                "id": rec["id"],
                "title": rec["title"],
                "company": rec["company"],
                "icon": rec["icon"],
                "location_city": rec["location_city"],
                "location_type": rec["location_type"],
                "duration": rec["duration"],
                "salary": rec["salary"],
                "openings": rec["openings"],
                "description": rec["description"],
                "perks": rec["perks"],
                "sectors": rec["sectors"],
                "match_pct": rec["match_pct"],
                "ml_probability": rec["ml_probability"],
                "cosine_similarity": rec["cosine_similarity"],
                "final_score": rec["final_score"],
                "match_reason": rec["match_reason"],
                "skill_matches": rec["skill_matches"],
                "interest_matches": rec["interest_matches"],
            })

        return jsonify({
            "success": True,
            "candidate": candidate,
            "recommendations": result_list,
            "model_info": {
                "type": "GradientBoosting + CosineSimilarity Ensemble",
                "weights": {"ml_model": 0.65, "content_similarity": 0.35}
            }
        })

    except Exception as e:
        logger.error(f"Error in /api/recommend: {str(e)}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/train", methods=["POST"])
def retrain_endpoint():
    """Retrain the model on demand"""
    global artifacts
    logger.info("Retraining model...")
    artifacts = train_model()
    return jsonify({"success": True, "message": "Model retrained successfully"})


# ─── Main ─────────────────────────────────────
if __name__ == "__main__":
    logger.info("Starting PM Internship ML API Server...")

    # Load or train the ML model automatically
    get_artifacts()

    # Automatically open the website
    threading.Timer(
        1.5,
        lambda: webbrowser.open("http://127.0.0.1:5000/")
    ).start()

    # Start Flask server
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
