import io
import json
import os
import re

from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_file, url_for)
from flask_login import (LoginManager, current_user, login_required,
                         login_user, logout_user)
from flask_wtf import CSRFProtect

from ml import detect, explain, fusion, job, sms, url
import report_pdf
from models import Check, User, db


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")

database_url = os.environ.get("DATABASE_URL")

if database_url:
    database_url = database_url.replace("postgres://", "postgresql://", 1)

    if database_url.startswith("postgresql://"):
        database_url = database_url.replace(
            "postgresql://", "postgresql+psycopg2://", 1
        )

    app.config["SQLALCHEMY_DATABASE_URI"] = database_url
else:
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///fraud_shield.db"

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

CSRFProtect(app)
db.init_app(app)
with app.app_context():
    db.create_all()
login_manager = LoginManager(app)
login_manager.login_view = "login"
app.add_template_filter(explain.highlight, "highlight")   # NEW: word highlighting on the result page

# mask=True -> long digit runs (OTPs, account numbers) are masked before storing
MODULES = {
    "job": dict(title="Fake Job / Internship Detector", ready=True, mask=False,
                predict=job.predict,
                hint="Paste the full job/internship posting or offer text."),
    "url": dict(title="Malicious URL / QR Scanner", ready=True, mask=False,
                predict=url.analyze, decode=url.decode_qr, accepts_image=True,
                hint="Paste a web link or UPI payment link (upi://pay...), or upload a QR code image above."),
    "sms": dict(title="SMS / Phishing Text Analyzer", ready=True, mask=True,
                predict=sms.predict,
                hint="Paste the full SMS or message text. Please blank out any OTP before pasting."),
}


@app.context_processor
def inject_modules():
    return {"MODULES": MODULES}


@login_manager.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        if not name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            flash("Enter a name and a valid email.", "danger")
        elif len(pw) < 8:
            flash("Password must be at least 8 characters.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("That email is already registered.", "danger")
        else:
            u = User(name=name, email=email)
            u.set_password(pw)
            db.session.add(u)
            db.session.commit()
            login_user(u)
            return redirect(url_for("home"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = User.query.filter_by(email=request.form.get("email", "").strip().lower()).first()
        if u and u.check_password(request.form.get("password", "")):
            login_user(u)
            return redirect(url_for("home"))
        flash("Wrong email or password.", "danger")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    logout_user()
    return redirect(url_for("home"))


@app.route("/profile")
@login_required
def profile():
    return render_template("profile.html", checks=current_user.checks)


def _run_check(module, text, image=None):
    """Shared by /check/<module> and /scan. Returns the new Check id.
    Raises ValueError / FileNotFoundError with a user-friendly message."""
    m = MODULES[module]
    kwargs = {}
    if m.get("accepts_image") and image is not None and image.filename:
        text = m["decode"](image.read())
        kwargs["from_qr"] = True
    res = m["predict"](text, **kwargs)
    if module in ("job", "sms"):                      # scan links hidden inside the text
        fusion.apply(res, text, module)
    stored = res.pop("store_text", None) or (re.sub(r"\d{4,}", "XXXX", text) if m["mask"] else text)
    c = Check(user_id=current_user.id, module=module, input_text=stored,
              risk=res["risk"], level=res["level"], details=json.dumps(res))
    db.session.add(c)
    db.session.commit()
    return c.id


@app.route("/check/<module>", methods=["GET", "POST"])
@login_required
def check(module):
    m = MODULES.get(module) or abort(404)
    if not m["ready"]:
        flash("This module isn't connected yet.", "warning")
        return redirect(url_for("home"))
    if request.method == "POST":
        text = request.form.get("text", "").strip()[:20000]
        img = request.files.get("image")
        try:
            cid = _run_check(module, text, img)
        except (ValueError, FileNotFoundError) as e:
            flash(str(e), "warning")
            return render_template("check.html", module=module, m=m,
                                   text="" if (img and img.filename) else text)
        return redirect(url_for("result", check_id=cid))
    return render_template("check.html", module=module, m=m, text="")


@app.route("/scan", methods=["GET", "POST"])
@login_required
def smart():
    """One box for everything: auto-detects job / url / sms (the user can override)."""
    if request.method == "POST":
        text = request.form.get("text", "").strip()[:20000]
        img = request.files.get("image")
        has_img = bool(img and img.filename)
        choice = request.form.get("module", "auto")
        module = choice if choice in MODULES else detect.detect(text, has_img)
        if has_img:
            module = "url"                            # images are only supported for QR codes
        if module is None:
            flash("Paste something to check, or upload a QR image.", "warning")
            return render_template("smart.html", text="")
        try:
            cid = _run_check(module, text, img if has_img else None)
        except (ValueError, FileNotFoundError) as e:
            flash(str(e), "warning")
            return render_template("smart.html", text="" if has_img else text)
        return redirect(url_for("result", check_id=cid, auto=1 if choice == "auto" else 0))
    return render_template("smart.html", text="")


@app.errorhandler(413)
def too_large(_):
    flash("That file is too large (limit 2 MB).", "warning")
    return redirect(url_for("home"))


@app.route("/result/<int:check_id>")
@login_required
def result(check_id):
    c = db.session.get(Check, check_id)
    if c is None or c.user_id != current_user.id:
        abort(404)
    return render_template("result.html", c=c, r=c.d, m=MODULES[c.module],
                           auto=request.args.get("auto") == "1")


@app.route("/result/<int:check_id>/report.pdf")
@login_required
def report(check_id):
    c = db.session.get(Check, check_id)
    if c is None or c.user_id != current_user.id:
        abort(404)
    pdf = report_pdf.build(c, c.d, MODULES[c.module]["title"], current_user.name)
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name=f"scam-shield-report-{c.id}.pdf")


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
