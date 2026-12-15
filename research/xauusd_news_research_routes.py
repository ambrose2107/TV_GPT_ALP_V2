"""Authenticated controls for the XAUUSD news-data workflow."""
import os, re, requests
from datetime import date
from flask import Blueprint, jsonify, render_template, request, session, redirect, url_for

news_research_bp = Blueprint("xauusd_news_research", __name__)
OWNER, REPO, BRANCH = "ambrose2107", "TV_GPT_ALP_V2", "GPTver_confluence_v4"
WORKFLOW = "xauusd-news-research-data.yml"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"

def _token():
    return os.environ.get("GITHUB_ACTIONS_TOKEN", "").strip()

def _auth():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized"}), 401
    if not _token():
        return jsonify({"error": "Add GITHUB_ACTIONS_TOKEN to Render with GitHub Actions read/write permission."}), 503
    return None

def _headers():
    return {"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}

@news_research_bp.get("/xauusd-news-research")
def page():
    if not session.get("logged_in"):
        return redirect(url_for("dashboard.login"))
    return render_template("xauusd_news_research.html")

@news_research_bp.post("/api/xauusd-news-research/dispatch")
def dispatch():
    auth = _auth()
    if auth: return auth
    body = request.get_json(silent=True) or {}
    start, end = str(body.get("start_date", "")).strip(), str(body.get("end_date", "")).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", end):
        return jsonify({"error": "Dates must use YYYY-MM-DD format."}), 400
    try:
        a, b = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        return jsonify({"error": "Invalid date."}), 400
    if a >= b: return jsonify({"error": "Start date must be earlier than end date."}), 400
    if (b-a).days > 1100: return jsonify({"error": "Maximum date range is 1,100 days per run."}), 400
    payload = {"ref": BRANCH, "inputs": {"start_date": start, "end_date": end, "include_event_resolution": "true" if body.get("include_event_resolution", True) else "false", "event_windows_utc": ""}}
    try:
        r = requests.post(f"{API}/actions/workflows/{WORKFLOW}/dispatches", headers=_headers(), json=payload, timeout=20)
        if r.status_code != 204:
            return jsonify({"error": f"GitHub dispatch failed ({r.status_code}): {r.text[:1000]}"}), 502
        return jsonify({"success": True, "message": "Workflow dispatch accepted.", "branch": BRANCH, "start_date": start, "end_date_exclusive": end}), 202
    except requests.RequestException as exc:
        return jsonify({"error": str(exc)}), 502

@news_research_bp.get("/api/xauusd-news-research/status")
def status():
    auth = _auth()
    if auth: return auth
    try:
        r = requests.get(f"{API}/actions/workflows/{WORKFLOW}/runs?branch={BRANCH}&per_page=5", headers=_headers(), timeout=20)
        if not r.ok: return jsonify({"error": f"GitHub status failed ({r.status_code}): {r.text[:800]}"}), 502
        runs = []
        for x in r.json().get("workflow_runs", []):
            runs.append({k: x.get(k) for k in ("id","status","conclusion","created_at","updated_at","html_url","head_branch","display_title")})
        return jsonify({"workflow": WORKFLOW, "branch": BRANCH, "runs": runs})
    except (requests.RequestException, ValueError) as exc:
        return jsonify({"error": str(exc)}), 502
