from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from config import Config
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config.from_object(Config)
db = SQLAlchemy(app)

# 数据库模型
class GrainOil(db.Model):
    __tablename__ = 'grain_oil'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    unit = db.Column(db.String(20), nullable=False)
    description = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    prices = db.relationship('PriceRecord', backref='grain_oil', lazy='dynamic', cascade='all, delete-orphan')

class PriceRecord(db.Model):
    __tablename__ = 'price_record'
    id = db.Column(db.Integer, primary_key=True)
    grain_oil_id = db.Column(db.Integer, db.ForeignKey('grain_oil.id'), nullable=False)
    price_date = db.Column(db.Date, nullable=False)
    price = db.Column(db.Float, nullable=False)
    source = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (db.UniqueConstraint('grain_oil_id', 'price_date'),)

# 创建数据库表
with app.app_context():
    db.create_all()

# 路由
@app.route('/')
def index():
    grain_oils = GrainOil.query.all()
    return render_template('index.html', grain_oils=grain_oils)

@app.route('/grain_oil/add', methods=['GET', 'POST'])
def add_grain_oil():
    if request.method == 'POST':
        name = request.form.get('name')
        unit = request.form.get('unit')
        description = request.form.get('description')
        
        if not name or not unit:
            flash('请填写完整信息', 'error')
            return redirect(url_for('add_grain_oil'))
        
        existing = GrainOil.query.filter_by(name=name).first()
        if existing:
            flash('该粮油品种已存在', 'error')
            return redirect(url_for('add_grain_oil'))
        
        grain_oil = GrainOil(name=name, unit=unit, description=description)
        db.session.add(grain_oil)
        db.session.commit()
        
        flash('粮油品种添加成功', 'success')
        return redirect(url_for('index'))
    
    return render_template('add_grain_oil.html')

@app.route('/grain_oil/<int:id>/edit', methods=['GET', 'POST'])
def edit_grain_oil(id):
    grain_oil = GrainOil.query.get_or_404(id)
    
    if request.method == 'POST':
        name = request.form.get('name')
        unit = request.form.get('unit')
        description = request.form.get('description')
        
        if not name or not unit:
            flash('请填写完整信息', 'error')
            return redirect(url_for('edit_grain_oil', id=id))
        
        existing = GrainOil.query.filter(GrainOil.id != id, GrainOil.name == name).first()
        if existing:
            flash('该粮油品种已存在', 'error')
            return redirect(url_for('edit_grain_oil', id=id))
        
        grain_oil.name = name
        grain_oil.unit = unit
        grain_oil.description = description
        db.session.commit()
        
        flash('粮油品种更新成功', 'success')
        return redirect(url_for('index'))
    
    return render_template('edit_grain_oil.html', grain_oil=grain_oil)

@app.route('/grain_oil/<int:id>/delete', methods=['POST'])
def delete_grain_oil(id):
    grain_oil = GrainOil.query.get_or_404(id)
    db.session.delete(grain_oil)
    db.session.commit()
    flash('粮油品种删除成功', 'success')
    return redirect(url_for('index'))

@app.route('/price/add', methods=['GET', 'POST'])
def add_price():
    if request.method == 'POST':
        grain_oil_id = request.form.get('grain_oil_id')
        price_date = request.form.get('price_date')
        price = request.form.get('price')
        source = request.form.get('source')
        
        if not grain_oil_id or not price_date or not price:
            flash('请填写完整信息', 'error')
            return redirect(url_for('add_price'))
        
        try:
            price = float(price)
            price_date = datetime.strptime(price_date, '%Y-%m-%d').date()
        except ValueError:
            flash('价格或日期格式错误', 'error')
            return redirect(url_for('add_price'))
        
        existing = PriceRecord.query.filter_by(
            grain_oil_id=grain_oil_id,
            price_date=price_date
        ).first()
        
        if existing:
            flash('该日期的价格记录已存在', 'error')
            return redirect(url_for('add_price'))
        
        price_record = PriceRecord(
            grain_oil_id=grain_oil_id,
            price_date=price_date,
            price=price,
            source=source
        )
        db.session.add(price_record)
        db.session.commit()
        
        flash('价格记录添加成功', 'success')
        return redirect(url_for('index'))
    
    grain_oils = GrainOil.query.all()
    return render_template('add_price.html', grain_oils=grain_oils)

@app.route('/price/<int:id>/edit', methods=['GET', 'POST'])
def edit_price(id):
    price_record = PriceRecord.query.get_or_404(id)
    
    if request.method == 'POST':
        price_date = request.form.get('price_date')
        price = request.form.get('price')
        source = request.form.get('source')
        
        if not price_date or not price:
            flash('请填写完整信息', 'error')
            return redirect(url_for('edit_price', id=id))
        
        try:
            price = float(price)
            price_date = datetime.strptime(price_date, '%Y-%m-%d').date()
        except ValueError:
            flash('价格或日期格式错误', 'error')
            return redirect(url_for('edit_price', id=id))
        
        existing = PriceRecord.query.filter(
            PriceRecord.id != id,
            PriceRecord.grain_oil_id == price_record.grain_oil_id,
            PriceRecord.price_date == price_date
        ).first()
        
        if existing:
            flash('该日期的价格记录已存在', 'error')
            return redirect(url_for('edit_price', id=id))
        
        price_record.price_date = price_date
        price_record.price = price
        price_record.source = source
        db.session.commit()
        
        flash('价格记录更新成功', 'success')
        return redirect(url_for('grain_oil_detail', id=price_record.grain_oil_id))
    
    return render_template('edit_price.html', price_record=price_record)

@app.route('/price/<int:id>/delete', methods=['POST'])
def delete_price(id):
    price_record = PriceRecord.query.get_or_404(id)
    grain_oil_id = price_record.grain_oil_id
    db.session.delete(price_record)
    db.session.commit()
    flash('价格记录删除成功', 'success')
    return redirect(url_for('grain_oil_detail', id=grain_oil_id))

@app.route('/grain_oil/<int:id>')
def grain_oil_detail(id):
    grain_oil = GrainOil.query.get_or_404(id)
    prices = PriceRecord.query.filter_by(grain_oil_id=id).order_by(PriceRecord.price_date).all()
    return render_template('grain_oil_detail.html', grain_oil=grain_oil, prices=prices)

@app.route('/analysis/<int:grain_oil_id>')
def analysis(grain_oil_id):
    grain_oil = GrainOil.query.get_or_404(grain_oil_id)
    return render_template('analysis.html', grain_oil=grain_oil)

@app.route('/api/price_data/<int:grain_oil_id>')
def get_price_data(grain_oil_id):
    prices = PriceRecord.query.filter_by(grain_oil_id=grain_oil_id).order_by(PriceRecord.price_date).all()
    
    dates = []
    prices_list = []
    
    for p in prices:
        dates.append(p.price_date.strftime('%Y-%m-%d'))
        prices_list.append(p.price)
    
    return jsonify({
        'dates': dates,
        'prices': prices_list,
        'grain_oil_name': GrainOil.query.get(grain_oil_id).name
    })

@app.route('/api/compare/<int:grain_oil_id>')
def get_comparison_data(grain_oil_id):
    prices = PriceRecord.query.filter_by(grain_oil_id=grain_oil_id).order_by(PriceRecord.price_date).all()
    
    if len(prices) < 2:
        return jsonify({
            'error': '数据不足，无法进行对比分析'
        })
    
    df = pd.DataFrame([{
        'date': p.price_date,
        'price': p.price
    } for p in prices])
    
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df.set_index('date', inplace=True)
    
    today = df.index[-1]
    
    # 计算各周期价格
    comparison = {
        'current_price': float(df['price'].iloc[-1]),
        'current_date': df.index[-1].strftime('%Y-%m-%d')
    }
    
    # 日对比（前一天）
    if len(df) >= 2:
        comparison['prev_day_price'] = float(df['price'].iloc[-2])
        comparison['prev_day_change'] = float(df['price'].iloc[-1] - df['price'].iloc[-2])
        comparison['prev_day_change_pct'] = float(((df['price'].iloc[-1] - df['price'].iloc[-2]) / df['price'].iloc[-2]) * 100)
    
    # 周对比（7天前）
    week_ago = today - timedelta(days=7)
    week_data = df[df.index <= week_ago]
    if len(week_data) > 0:
        comparison['week_ago_price'] = float(week_data['price'].iloc[-1])
        comparison['week_change'] = float(df['price'].iloc[-1] - week_data['price'].iloc[-1])
        comparison['week_change_pct'] = float(((df['price'].iloc[-1] - week_data['price'].iloc[-1]) / week_data['price'].iloc[-1]) * 100)
    
    # 月对比（30天前）
    month_ago = today - timedelta(days=30)
    month_data = df[df.index <= month_ago]
    if len(month_data) > 0:
        comparison['month_ago_price'] = float(month_data['price'].iloc[-1])
        comparison['month_change'] = float(df['price'].iloc[-1] - month_data['price'].iloc[-1])
        comparison['month_change_pct'] = float(((df['price'].iloc[-1] - month_data['price'].iloc[-1]) / month_data['price'].iloc[-1]) * 100)
    
    # 统计数据
    comparison['max_price'] = float(df['price'].max())
    comparison['min_price'] = float(df['price'].min())
    comparison['avg_price'] = float(df['price'].mean())
    comparison['std_price'] = float(df['price'].std())
    
    return jsonify(comparison)

@app.route('/api/prediction/<int:grain_oil_id>')
def get_prediction(grain_oil_id):
    prices = PriceRecord.query.filter_by(grain_oil_id=grain_oil_id).order_by(PriceRecord.price_date).all()
    
    if len(prices) < 10:
        return jsonify({
            'error': '数据不足，无法进行预测分析（至少需要10条记录）'
        })
    
    df = pd.DataFrame([{
        'date': p.price_date,
        'price': p.price
    } for p in prices])
    
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # 准备特征数据：将日期转换为天数（从最早日期开始）
    df['days'] = (df['date'] - df['date'].min()).dt.days
    
    X = df[['days']].values
    y = df['price'].values
    
    # 训练线性回归模型
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 计算模型评估指标
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    # 预测未来价格
    last_day = df['days'].max()
    future_days = [last_day + 7, last_day + 14, last_day + 30]  # 7天、14天、30天
    future_dates = [df['date'].max() + timedelta(days=days - last_day) for days in future_days]
    
    predictions = model.predict(np.array(future_days).reshape(-1, 1))
    
    # 计算预测区间（基于历史标准差）
    std_dev = df['price'].std()
    
    prediction_results = []
    for i, (pred, date) in enumerate(zip(predictions, future_dates)):
        prediction_results.append({
            'days_ahead': [7, 14, 30][i],
            'prediction_date': date.strftime('%Y-%m-%d'),
            'predicted_price': float(pred),
            'lower_bound': float(pred - 2 * std_dev),
            'upper_bound': float(pred + 2 * std_dev)
        })
    
    # 历史数据用于图表
    historical_dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
    historical_prices = df['price'].tolist()
    
    # 预测点（包括最后一个历史点以连接图表）
    prediction_dates = [df['date'].max().strftime('%Y-%m-%d')] + [p['prediction_date'] for p in prediction_results]
    prediction_prices = [df['price'].iloc[-1]] + [p['predicted_price'] for p in prediction_results]
    lower_bounds = [df['price'].iloc[-1]] + [p['lower_bound'] for p in prediction_results]
    upper_bounds = [df['price'].iloc[-1]] + [p['upper_bound'] for p in prediction_results]
    
    return jsonify({
        'model_evaluation': {
            'train_score': float(train_score),
            'test_score': float(test_score),
            'coefficient': float(model.coef_[0]),
            'intercept': float(model.intercept_)
        },
        'predictions': prediction_results,
        'historical_data': {
            'dates': historical_dates,
            'prices': historical_prices
        },
        'prediction_chart': {
            'dates': prediction_dates,
            'prices': prediction_prices,
            'lower_bounds': lower_bounds,
            'upper_bounds': upper_bounds
        }
    })

@app.route('/api/anomaly/<int:grain_oil_id>')
def get_anomaly_detection(grain_oil_id):
    prices = PriceRecord.query.filter_by(grain_oil_id=grain_oil_id).order_by(PriceRecord.price_date).all()
    
    if len(prices) < 5:
        return jsonify({
            'error': '数据不足，无法进行异常检测（至少需要5条记录）'
        })
    
    df = pd.DataFrame([{
        'date': p.price_date,
        'price': p.price
    } for p in prices])
    
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # 计算价格变化率
    df['price_change'] = df['price'].pct_change() * 100
    
    # 计算均值和标准差
    mean_change = df['price_change'].mean()
    std_change = df['price_change'].std()
    
    # 定义异常阈值（2倍标准差）
    threshold = 2 * std_change
    
    # 检测异常波动
    anomalies = []
    for i in range(1, len(df)):
        change = df['price_change'].iloc[i]
        if abs(change - mean_change) > threshold:
            anomalies.append({
                'date': df['date'].iloc[i].strftime('%Y-%m-%d'),
                'price': float(df['price'].iloc[i]),
                'prev_price': float(df['price'].iloc[i-1]),
                'change_pct': float(change),
                'is_above_threshold': change > (mean_change + threshold),
                'is_below_threshold': change < (mean_change - threshold)
            })
    
    # 当前状态检测
    latest_change = df['price_change'].iloc[-1] if len(df) > 1 else 0
    
    current_status = {
        'latest_date': df['date'].iloc[-1].strftime('%Y-%m-%d'),
        'latest_price': float(df['price'].iloc[-1]),
        'latest_change_pct': float(latest_change),
        'is_anomaly': abs(latest_change - mean_change) > threshold,
        'anomaly_type': '异常上涨' if latest_change > (mean_change + threshold) else 
                        '异常下跌' if latest_change < (mean_change - threshold) else '正常'
    }
    
    return jsonify({
        'current_status': current_status,
        'anomalies': anomalies,
        'statistics': {
            'mean_change_pct': float(mean_change),
            'std_change_pct': float(std_change),
            'threshold_pct': float(threshold),
            'total_anomalies': len(anomalies)
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
