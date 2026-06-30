from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

# 用户表
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)  # 区分管理员和普通用户

# 检测记录表
class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_path = db.Column(db.String(200), nullable=False) # 图片存储路径
    result = db.Column(db.String(50), nullable=False)     # 检测结果(如: 成熟)
    confidence = db.Column(db.Float, nullable=False)       # 置信度(如: 0.98)
    timestamp = db.Column(db.DateTime, default=datetime.now) # 时间