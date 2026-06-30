# app.py
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.utils import secure_filename
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash # 建议引入这个库做真加密

# ================= 配置区域 =================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'my_secret_key_123456'  # 用于加密Session，随便写
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///banana.db' # 使用SQLite数据库，自动生成
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# 确保上传文件夹存在
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# 初始化插件
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login' # 未登录时跳转的路由

# ================= 数据库模型 =================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_path = db.Column(db.String(200), nullable=False)
    result = db.Column(db.String(50), nullable=False)     # 存中文结果
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.now)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ================= 深度学习模型加载 =================
# 1. 定义类别 (必须与 dataset/train 下文件夹排序一致: o->r->ro->u)
CLASSES = ['over ripe', 'ripe', 'rotten', 'unripe']

# 2. 中文映射与颜色配置
CLASS_INFO = {
    'over ripe': {'name': '过熟 (Over Ripe)', 'color': 'text-warning', 'desc': '建议尽快食用或制作甜点'},
    'ripe':      {'name': '适熟 (Ripe)',      'color': 'text-success', 'desc': '口感最佳，营养丰富'},
    'rotten':    {'name': '腐烂 (Rotten)',    'color': 'text-danger',  'desc': '不可食用，请丢弃'},
    'unripe':    {'name': '未熟 (Unripe)',    'color': 'text-info',    'desc': '建议催熟后再食用'}
}

# 3. 加载模型结构与权重
device = torch.device("cpu") # Web端推理通常使用CPU
try:
    # 修复警告：使用 weights=None 代替 pretrained=False
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASSES)) # 修改为4分类
    
    # 加载训练好的权重
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        print(">>> 模型权重加载成功！")
    else:
        print(">>> 警告：未找到 best_model.pth，将使用随机权重（预测结果将不准确）")
    
    model.eval() #以此模式运行
except Exception as e:
    print(f">>> 模型加载出错: {e}")

# 4. 图片预处理函数
def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)

# ================= 路由逻辑 =================

@app.route('/')
@login_required
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
@login_required
def detect():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    
    if file:
        # 保存图片
        filename = secure_filename(file.filename)
        # 加上时间戳防止重名覆盖
        filename = datetime.now().strftime("%Y%m%d%H%M%S") + "_" + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # 模型推理
        try:
            img_tensor = process_image(filepath)
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                top_p, top_class = probabilities.topk(1, dim=1)
                
                # 获取结果
                idx = top_class.item()
                raw_label = CLASSES[idx]
                info = CLASS_INFO.get(raw_label, {})
                
                result_cn = info.get('name', raw_label)
                color_class = info.get('color', 'text-dark')
                confidence = round(top_p.item() * 100, 2)

            # 存入数据库
            new_record = DetectionRecord(
                user_id=current_user.id,
                image_path=filename,
                result=result_cn,
                confidence=confidence
            )
            db.session.add(new_record)
            db.session.commit()

            return render_template('index.html', 
                                   filename=filename, 
                                   result=result_cn, 
                                   confidence=confidence,
                                   color_class=color_class)
        except Exception as e:
            return f"检测过程中发生错误: {str(e)}"

@app.route('/history')
@login_required
def history():
    # 查询当前用户的所有记录，按时间倒序
    records = DetectionRecord.query.filter_by(user_id=current_user.id)\
                                   .order_by(DetectionRecord.timestamp.desc()).all()
    return render_template('history.html', records=records)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # 先查询用户是否存在
        user = User.query.filter_by(username=username).first()
        
        if user is None:
            # 情况1：数据库里没找到这个用户名
            flash('用户不存在，请检查用户名或去注册', 'danger')
        # 使用 check_password_hash 自动剥离盐值并比对哈希
        elif not check_password_hash(user.password, password):
            # 情况2：用户存在，但密码对不上
            flash('密码输入有误，请重试', 'danger')
        else:
            # 情况3：用户名存在且密码正确 -> 登录成功
            login_user(user)
            # 登录成功提示
            # flash('登录成功，欢迎回来！', 'success') 
            return redirect(url_for('index'))
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # 检查是否已存在
        if User.query.filter_by(username=username).first():
            flash('用户名已存在')
            return redirect(url_for('register'))
            
        # 简单判定：如果用户名是 admin，则赋予管理员权限 (方便测试)
        is_admin = True if username == 'admin' else False
        
        # 使用 generate_password_hash 将明文密码变成带盐的哈希密文
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, password=hashed_password, is_admin=is_admin)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/admin')
@login_required
def admin():
    # 权限校验
    if not current_user.is_admin:
        return "<h1>403 Forbidden - 您没有管理员权限</h1>", 403
    
    users = User.query.all()
    return render_template('admin.html', users=users)


# --- 1. 删除检测记录的功能 ---
@app.route('/delete_record/<int:record_id>', methods=['POST'])
@login_required
def delete_record(record_id):
    record = DetectionRecord.query.get_or_404(record_id)
    
    # 安全检查：确保只能删除自己的记录
    if record.user_id != current_user.id:
        flash('您没有权限删除此记录', 'danger')
        return redirect(url_for('history'))
        
    try:
        db.session.delete(record)
        db.session.commit()
        flash('记录已删除', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'删除失败: {e}', 'danger')
        
    return redirect(url_for('history'))

# --- 2. 管理员删除用户的功能 ---
@app.route('/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if not current_user.is_admin:
        return "无权操作", 403
    
    user = User.query.get_or_404(user_id)
    
    # 防止管理员删除自己
    if user.id == current_user.id:
        flash('不能删除当前登录的管理员账号', 'warning')
        return redirect(url_for('admin'))

    try:
        # 先删除该用户关联的所有检测记录（级联删除）
        DetectionRecord.query.filter_by(user_id=user.id).delete()
        # 再删除用户
        db.session.delete(user)
        db.session.commit()
        flash(f'用户 {user.username} 及其记录已删除', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'操作失败: {e}', 'danger')
        
    return redirect(url_for('admin'))

# --- 3. 管理员切换用户权限的功能 (作为“编辑”演示) ---
@app.route('/toggle_admin/<int:user_id>', methods=['POST'])
@login_required
def toggle_admin(user_id):
    if not current_user.is_admin:
        return "无权操作", 403
        
    user = User.query.get_or_404(user_id)
    
    # 防止取消自己的管理员权限
    if user.id == current_user.id:
        flash('不能更改自己的权限状态', 'warning')
        return redirect(url_for('admin'))
        
    try:
        # 状态取反
        user.is_admin = not user.is_admin
        db.session.commit()
        status = "管理员" if user.is_admin else "普通用户"
        flash(f'用户 {user.username} 已变更为: {status}', 'success')
    except Exception as e:
        flash(f'操作失败: {e}', 'danger')
        
    return redirect(url_for('admin'))

# app.py 中添加
@app.route('/statistics')
@login_required
def statistics():
    # 获取当前用户的所有记录
    records = DetectionRecord.query.filter_by(user_id=current_user.id).all()
    
    # 统计各类别数量
    stats = {
        '过熟 (Over Ripe)': 0,
        '适熟 (Ripe)': 0,
        '腐烂 (Rotten)': 0,
        '未熟 (Unripe)': 0
    }
    
    for r in records:
        if r.result in stats:
            stats[r.result] += 1
            
    # 转换为列表供前端图表使用
    labels = list(stats.keys())
    data = list(stats.values())
    total = sum(data)
    
    return render_template('statistics.html', labels=labels, data=data, total=total)

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        old_pass = request.form.get('old_password')
        new_pass = request.form.get('new_password')
        confirm_pass = request.form.get('confirm_password')
        
        # 1. 验证旧密码：使用 check_password_hash 将数据库里的密文与用户输入的明文进行比对
        if not check_password_hash(current_user.password, old_pass):
            flash('旧密码错误，请重新输入', 'danger')
            
        # 2. 验证两次新密码输入是否一致
        elif new_pass != confirm_pass:
            flash('两次新密码输入不一致，请检查', 'danger')
            
        else:
            # 3. 保存新密码：必须使用 generate_password_hash 重新生成加盐的哈希密文
            current_user.password = generate_password_hash(new_pass)
            db.session.commit()
            
            flash('密码修改成功，请重新登录', 'success')
            logout_user()  # 强制退出，要求用新密码重新登录
            return redirect(url_for('login'))
            
    return render_template('profile.html')

# ================= 主程序入口 =================
if __name__ == '__main__':
    # 自动创建数据库表
    with app.app_context():
        db.create_all()
        print(">>> 数据库检查完毕")
    
    # 启动服务
    app.run(debug=True, port=5000)