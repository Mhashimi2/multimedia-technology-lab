"""Local web interface for the three Multimedia Technology labs."""

import os
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from files.jobs import LABS, MAX_UPLOAD_BYTES, JobManager, SubmissionError


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "files"


def create_app():
    app = Flask(__name__, template_folder=WEB / "templates", static_folder=WEB / "static")
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES + 64 * 1024,
        MAX_FORM_PARTS=8,
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    )
    jobs = JobManager(ROOT, app.logger)
    app.extensions["lab_jobs"] = jobs

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            sample_urls={module: url_for("sample", module=module) for module in LABS},
            max_upload_bytes=MAX_UPLOAD_BYTES,
        )

    @app.get("/sample/<module>")
    def sample(module):
        lab = LABS.get(module)
        if lab is None or not (ROOT / lab.sample).is_file():
            abort(404)
        return send_file(ROOT / lab.sample, conditional=True)

    @app.post("/api/jobs/<uuid:job_id>")
    def start_job(job_id):
        check_request()
        try:
            job = jobs.submit(job_id, request.form.get("module"), request.form.get("sample") == "1",
                              request.files.get("upload"))
        except SubmissionError as error:
            return jsonify(error=str(error)), error.status
        return jsonify(jobs.snapshot(job)), 202

    @app.get("/api/jobs/<uuid:job_id>")
    def job_status(job_id):
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="This run has been cleared or has expired."), 404
        response = jsonify(jobs.snapshot(job))
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.delete("/api/jobs/<uuid:job_id>")
    def cancel_job(job_id):
        check_request()
        jobs.cancel(job_id)
        return "", 204

    @app.get("/api/jobs/<uuid:job_id>/media/<name>")
    def job_media(job_id, name):
        path = jobs.media(job_id, name)
        if path is None:
            abort(404)
        try:
            return send_file(path, conditional=True, max_age=0)
        except FileNotFoundError:
            abort(404)

    @app.errorhandler(RequestEntityTooLarge)
    def large_upload(_error):
        return jsonify(error="Choose a file no larger than 100 MB."), 413

    def check_request():
        # A page on a different origin cannot submit a job with this header.
        if request.headers.get("X-Lab-Request") != "1":
            abort(403)

    return app


if __name__ == "__main__":
    os.chdir(ROOT)
    app = create_app()
    try:
        app.run(host="127.0.0.1", port=5000, use_reloader=False)
    finally:
        app.extensions["lab_jobs"].close()
