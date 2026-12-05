import json
from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    checks = db.relationship("Check", backref="user", lazy=True,
                             order_by="Check.created_at.desc()")

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)


class Check(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    module = db.Column(db.String(10), nullable=False)      # job | url | sms
    input_text = db.Column(db.Text, nullable=False)        # masked for sms/upi
    risk = db.Column(db.Float, nullable=False)             # 0-100
    level = db.Column(db.String(10), nullable=False)       # Low | Medium | High
    details = db.Column(db.Text, nullable=False)           # JSON string
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    @property
    def d(self):
        return json.loads(self.details)
