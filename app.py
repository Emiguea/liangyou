from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, make_response
from flask_sqlalchemy import SQLAlchemy
from config import Config
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import warnings
import io
import csv
import json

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

class SystemSettings(db.Model):
    __tablename__ = 'system_settings'
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(100), unique=True, nullable=False)
    value = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

def init_db():
    with app.app_context():
        db.create_all()

# 辅助函数
def get_settings():
    settings = {}
    for setting in SystemSettings.query.all():
        try:
            settings[setting.key] = json.loads(setting.value)
        except:
            settings[setting.key] = setting.value
    return settings

def get_or_create_setting(key, default_value):
    setting = SystemSettings.query.filter_by(key=key).first()
    if not setting:
        setting = SystemSettings(key=key, value=json.dumps(default_value))
        db.session.add(setting)
        db.session.commit()
        return default_value
    try:
        return json.loads(setting.value)
    except:
        return setting.value

def update_setting(key, value):
    setting = SystemSettings.query.filter_by(key=key).first()
    if not setting:
        setting = SystemSettings(key=key)
        db.session.add(setting)
    setting.value = json.dumps(value)
    db.session.commit()

def get_all_anomalies():
    all_anomalies = []
    varieties = GrainOil.query.all()
    
    for variety in varieties:
        prices = PriceRecord.query.filter_by(grain_oil_id=variety.id).order_by(PriceRecord.price_date).all()
        if len(prices) < 5:
            continue
            
        df = pd.DataFrame([{
            'date': p.price_date,
            'price': p.price,
            'price_id': p.id
        } for p in prices])
        
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        df['price_change'] = df['price'].pct_change() * 100
        
        mean_change = df['price_change'].mean()
        std_change = df['price_change'].std()
        threshold = 2 * std_change
        
        for i in range(1, len(df)):
            change = df['price_change'].iloc[i]
            if abs(change - mean_change) > threshold:
                all_anomalies.append({
                    'variety_name': variety.name,
                    'variety_id': variety.id,
                    'date': df['date'].iloc[i].strftime('%Y-%m-%d'),
                    'current_price': float(df['price'].iloc[i]),
                    'prev_price': float(df['price'].iloc[i-1]),
                    'change_pct': float(change),
                    'type': 'up' if change > (mean_change + threshold) else 'down',
                    'price_id': int(df['price_id'].iloc[i])
                })
    
    return sorted(all_anomalies, key=lambda x: x['date'], reverse=True)

# ========== 新路由 ==========

# 数据总览
@app.route('/')
@app.route('/dashboard')
def dashboard():
    varieties = GrainOil.query.all()
    variety_count = len(varieties)
    price_count = PriceRecord.query.count()
    
    today = datetime.now().date()
    today_count = PriceRecord.query.filter(
        db.func.date(PriceRecord.created_at) == today
    ).count()
    
    # 获取最近异常
    anomalies = get_all_anomalies()
    anomaly_count = len(anomalies)
    
    # 获取最近价格记录
    recent_prices = PriceRecord.query.order_by(
        PriceRecord.price_date.desc(),
        PriceRecord.created_at.desc()
    ).limit(10).all()
    
    # 获取最近预警（带品种名）
    recent_anomalies = anomalies[:5]
    
    stats = {
        'variety_count': variety_count,
        'price_count': price_count,
        'today_count': today_count,
        'anomaly_count': anomaly_count
    }
    
    return render_template('dashboard.html',
                         active_page='dashboard',
                         stats=stats,
                         varieties=varieties,
                         recent_prices=recent_prices,
                         recent_anomalies=recent_anomalies)

# 品种列表
@app.route('/variety/list')
def variety_list():
    varieties = GrainOil.query.all()
    return render_template('variety_list.html',
                         active_page='variety_list',
                         varieties=varieties,
                         PriceRecord=PriceRecord)

# 批量导入品种
@app.route('/variety/import', methods=['GET', 'POST'])
def variety_import():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            flash('请选择文件', 'error')
            return redirect(url_for('variety_import'))
        
        try:
            if file.filename.endswith('.csv'):
                df = pd.read_csv(file)
            elif file.filename.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file)
            else:
                flash('不支持的文件格式', 'error')
                return redirect(url_for('variety_import'))
            
            # 标准化列名
            df.columns = [col.strip() for col in df.columns]
            
            # 尝试匹配列名
            name_col = None
            unit_col = None
            desc_col = None
            
            for col in df.columns:
                col_lower = col.lower()
                if '品种' in col or 'name' in col_lower:
                    name_col = col
                elif '单位' in col or 'unit' in col_lower:
                    unit_col = col
                elif '描述' in col or 'desc' in col_lower:
                    desc_col = col
            
            if not name_col or not unit_col:
                flash('无法识别列名，请确保包含"品种名称"和"计量单位"列', 'error')
                return redirect(url_for('variety_import'))
            
            success_count = 0
            skip_count = 0
            
            for _, row in df.iterrows():
                name = str(row[name_col]).strip() if pd.notna(row[name_col]) else ''
                unit = str(row[unit_col]).strip() if pd.notna(row[unit_col]) else ''
                description = str(row[desc_col]).strip() if desc_col and pd.notna(row[desc_col]) else ''
                
                if not name or not unit:
                    skip_count += 1
                    continue
                
                # 检查是否已存在
                existing = GrainOil.query.filter_by(name=name).first()
                if existing:
                    skip_count += 1
                    continue
                
                variety = GrainOil(name=name, unit=unit, description=description)
                db.session.add(variety)
                success_count += 1
            
            db.session.commit()
            flash(f'成功导入 {success_count} 个品种，跳过 {skip_count} 个已存在或无效的记录', 'success')
            return redirect(url_for('variety_list'))
            
        except Exception as e:
            flash(f'导入失败：{str(e)}', 'error')
            return redirect(url_for('variety_import'))
    
    return render_template('variety_import.html', active_page='variety_import')

# 价格中心
@app.route('/price/center', methods=['GET', 'POST'])
def price_center():
    if request.method == 'POST':
        grain_oil_id = request.form.get('grain_oil_id')
        price_date = request.form.get('price_date')
        price = request.form.get('price')
        source = request.form.get('source')
        
        if not grain_oil_id or not price_date or not price:
            flash('请填写完整信息', 'error')
            return redirect(url_for('price_center'))
        
        try:
            price = float(price)
            price_date = datetime.strptime(price_date, '%Y-%m-%d').date()
        except ValueError:
            flash('价格或日期格式错误', 'error')
            return redirect(url_for('price_center'))
        
        existing = PriceRecord.query.filter_by(
            grain_oil_id=grain_oil_id,
            price_date=price_date
        ).first()
        
        if existing:
            flash('该日期的价格记录已存在', 'error')
            return redirect(url_for('price_center'))
        
        price_record = PriceRecord(
            grain_oil_id=grain_oil_id,
            price_date=price_date,
            price=price,
            source=source
        )
        db.session.add(price_record)
        db.session.commit()
        
        flash('价格记录添加成功', 'success')
        return redirect(url_for('price_center'))
    
    varieties = GrainOil.query.all()
    recent_prices = PriceRecord.query.order_by(
        PriceRecord.created_at.desc()
    ).limit(10).all()
    
    return render_template('price_center.html',
                         active_page='price_center',
                         varieties=varieties,
                         recent_prices=recent_prices)

# 历史价格查询
@app.route('/price/query')
def price_query():
    variety_id = request.args.get('variety_id')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    sort = request.args.get('sort', 'date_desc')
    
    query = PriceRecord.query
    
    if variety_id:
        query = query.filter_by(grain_oil_id=variety_id)
    
    if start_date:
        try:
            start = datetime.strptime(start_date, '%Y-%m-%d').date()
            query = query.filter(PriceRecord.price_date >= start)
        except:
            pass
    
    if end_date:
        try:
            end = datetime.strptime(end_date, '%Y-%m-%d').date()
            query = query.filter(PriceRecord.price_date <= end)
        except:
            pass
    
    # 排序
    if sort == 'date_asc':
        query = query.order_by(PriceRecord.price_date.asc())
    elif sort == 'price_desc':
        query = query.order_by(PriceRecord.price.desc())
    elif sort == 'price_asc':
        query = query.order_by(PriceRecord.price.asc())
    else:
        query = query.order_by(PriceRecord.price_date.desc())
    
    prices = query.all()
    varieties = GrainOil.query.all()
    
    # 统计信息
    if prices:
        price_values = [p.price for p in prices]
        stats = {
            'total_count': len(prices),
            'max_price': max(price_values),
            'min_price': min(price_values),
            'avg_price': sum(price_values) / len(price_values)
        }
    else:
        stats = {
            'total_count': 0,
            'max_price': 0,
            'min_price': 0,
            'avg_price': 0
        }
    
    return render_template('price_query.html',
                         active_page='price_query',
                         prices=prices,
                         varieties=varieties,
                         stats=stats)

# 异常波动页面
@app.route('/price/anomaly')
def price_anomaly():
    variety_id = request.args.get('variety_id')
    anomaly_type = request.args.get('type')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    all_anomalies = get_all_anomalies()
    
    # 筛选
    filtered = all_anomalies
    if variety_id:
        filtered = [a for a in filtered if str(a['variety_id']) == variety_id]
    if anomaly_type:
        filtered = [a for a in filtered if a['type'] == anomaly_type]
    if start_date:
        filtered = [a for a in filtered if a['date'] >= start_date]
    if end_date:
        filtered = [a for a in filtered if a['date'] <= end_date]
    
    # 统计
    up_count = len([a for a in filtered if a['type'] == 'up'])
    down_count = len([a for a in filtered if a['type'] == 'down'])
    
    # 获取阈值
    threshold = get_or_create_setting('alert_threshold', 5) / 100.0
    
    stats = {
        'total_anomalies': len(filtered),
        'up_anomalies': up_count,
        'down_anomalies': down_count,
        'threshold': threshold
    }
    
    varieties = GrainOil.query.all()
    
    return render_template('price_anomaly.html',
                         active_page='price_anomaly',
                         anomalies=filtered,
                         varieties=varieties,
                         stats=stats)

# 走势对比
@app.route('/analysis/trend-compare')
def trend_compare():
    varieties = GrainOil.query.all()
    return render_template('trend_compare.html',
                         active_page='trend_compare',
                         varieties=varieties)

# 趋势预测
@app.route('/analysis/price-forecast')
def price_forecast():
    varieties = GrainOil.query.all()
    selected_id = request.args.get('variety_id')
    return render_template('price_forecast.html',
                         active_page='price_forecast',
                         varieties=varieties,
                         selected_id=int(selected_id) if selected_id else None)

# 系统设置
@app.route('/system/settings')
def system_settings():
    settings = get_settings()
    
    # 统计信息
    stats = {
        'variety_count': GrainOil.query.count(),
        'price_count': PriceRecord.query.count(),
        'anomaly_count': len(get_all_anomalies())
    }
    
    return render_template('system_settings.html',
                         active_page='system_settings',
                         settings=settings,
                         stats=stats)

# 更新设置
@app.route('/system/settings/update', methods=['POST'])
def update_settings():
    alert_threshold = request.form.get('alert_threshold', 5)
    confidence_level = request.form.get('confidence_level', 1.96)
    alert_email = request.form.get('alert_email') == 'on'
    alert_browser = request.form.get('alert_browser') == 'on'
    refresh_interval = request.form.get('refresh_interval', 300)
    
    update_setting('alert_threshold', float(alert_threshold))
    update_setting('confidence_level', float(confidence_level))
    update_setting('alert_email', alert_email)
    update_setting('alert_browser', alert_browser)
    update_setting('refresh_interval', int(refresh_interval))
    
    flash('设置已保存', 'success')
    return redirect(url_for('system_settings'))

# 导出数据库
@app.route('/system/export-database')
def export_database():
    varieties = GrainOil.query.all()
    prices = PriceRecord.query.all()
    
    export_data = {
        'export_time': datetime.now().isoformat(),
        'varieties': [
            {
                'id': v.id,
                'name': v.name,
                'unit': v.unit,
                'description': v.description
            } for v in varieties
        ],
        'prices': [
            {
                'id': p.id,
                'grain_oil_id': p.grain_oil_id,
                'price_date': p.price_date.strftime('%Y-%m-%d'),
                'price': p.price,
                'source': p.source
            } for p in prices
        ]
    }
    
    response = make_response(json.dumps(export_data, ensure_ascii=False, indent=2))
    response.headers['Content-Type'] = 'application/json'
    response.headers['Content-Disposition'] = f'attachment; filename=liangyou_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    return response

# 清空价格数据
@app.route('/system/clear-price-data', methods=['POST'])
def clear_price_data():
    try:
        PriceRecord.query.delete()
        db.session.commit()
        return jsonify({'success': True, 'message': '数据已清空'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

# 价格批量导入
@app.route('/price/import', methods=['POST'])
def price_import():
    file = request.files.get('file')
    if not file:
        flash('请选择文件', 'error')
        return redirect(url_for('price_center'))
    
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        else:
            flash('不支持的文件格式', 'error')
            return redirect(url_for('price_center'))
        
        df.columns = [col.strip() for col in df.columns]
        
        # 匹配列名
        name_col = None
        date_col = None
        price_col = None
        source_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if '品种' in col or 'name' in col_lower:
                name_col = col
            elif '日期' in col or 'date' in col_lower:
                date_col = col
            elif '价格' in col or 'price' in col_lower:
                price_col = col
            elif '来源' in col or 'source' in col_lower:
                source_col = col
        
        if not name_col or not date_col or not price_col:
            flash('无法识别列名，请确保包含"品种名称"、"日期"和"价格"列', 'error')
            return redirect(url_for('price_center'))
        
        success_count = 0
        skip_count = 0
        
        for _, row in df.iterrows():
            name = str(row[name_col]).strip() if pd.notna(row[name_col]) else ''
            date_str = str(row[date_col]).strip() if pd.notna(row[date_col]) else ''
            price_val = row[price_col]
            source = str(row[source_col]).strip() if source_col and pd.notna(row[source_col]) else ''
            
            if not name or not date_str or pd.isna(price_val):
                skip_count += 1
                continue
            
            # 查找品种
            variety = GrainOil.query.filter(db.func.lower(GrainOil.name) == name.lower()).first()
            if not variety:
                skip_count += 1
                continue
            
            # 解析日期
            try:
                if isinstance(row[date_col], datetime):
                    price_date = row[date_col].date()
                elif isinstance(row[date_col], pd.Timestamp):
                    price_date = row[date_col].date()
                else:
                    price_date = pd.to_datetime(date_str).date()
            except:
                skip_count += 1
                continue
            
            try:
                price = float(price_val)
            except:
                skip_count += 1
                continue
            
            # 检查是否已存在
            existing = PriceRecord.query.filter_by(
                grain_oil_id=variety.id,
                price_date=price_date
            ).first()
            
            if existing:
                skip_count += 1
                continue
            
            price_record = PriceRecord(
                grain_oil_id=variety.id,
                price_date=price_date,
                price=price,
                source=source
            )
            db.session.add(price_record)
            success_count += 1
        
        db.session.commit()
        flash(f'成功导入 {success_count} 条价格记录，跳过 {skip_count} 条', 'success')
        return redirect(url_for('price_query'))
        
    except Exception as e:
        flash(f'导入失败：{str(e)}', 'error')
        return redirect(url_for('price_center'))

# ========== 新API接口 ==========

# 获取所有品种价格趋势（用于数据总览）
@app.route('/api/all_price_trends')
def api_all_price_trends():
    varieties = GrainOil.query.all()
    result = {}
    
    for variety in varieties:
        prices = PriceRecord.query.filter_by(
            grain_oil_id=variety.id
        ).order_by(PriceRecord.price_date).limit(90).all()
        
        if len(prices) >= 2:
            result[variety.name] = {
                'dates': [p.price_date.strftime('%Y-%m-%d') for p in prices],
                'prices': [p.price for p in prices]
            }
    
    return jsonify(result)

# 多品种对比
@app.route('/api/compare_multi')
def api_compare_multi():
    variety_ids = request.args.get('variety_ids', '').split(',')
    period = request.args.get('period', '30')
    
    result = {}
    
    for vid in variety_ids:
        if not vid:
            continue
            
        variety = GrainOil.query.get(int(vid))
        if not variety:
            continue
        
        query = PriceRecord.query.filter_by(grain_oil_id=variety.id)
        
        if period != 'all':
            try:
                days = int(period)
                cutoff_date = datetime.now().date() - timedelta(days=days)
                query = query.filter(PriceRecord.price_date >= cutoff_date)
            except:
                pass
        
        prices = query.order_by(PriceRecord.price_date).all()
        
        if len(prices) >= 2:
            result[variety.name] = {
                'dates': [p.price_date.strftime('%Y-%m-%d') for p in prices],
                'prices': [p.price for p in prices]
            }
    
    return jsonify(result)

# 详细预测API（支持参数）
@app.route('/api/forecast_detailed')
def api_forecast_detailed():
    variety_id = request.args.get('variety_id')
    period = request.args.get('period', '90')
    forecast_days = request.args.get('forecast_days', '14')
    confidence = request.args.get('confidence', '1.96')
    
    if not variety_id:
        return jsonify({'error': '请选择品种'})
    
    variety = GrainOil.query.get(int(variety_id))
    if not variety:
        return jsonify({'error': '品种不存在'})
    
    query = PriceRecord.query.filter_by(grain_oil_id=variety.id)
    
    if period != 'all':
        try:
            days = int(period)
            cutoff_date = datetime.now().date() - timedelta(days=days)
            query = query.filter(PriceRecord.price_date >= cutoff_date)
        except:
            pass
    
    prices = query.order_by(PriceRecord.price_date).all()
    
    if len(prices) < 10:
        return jsonify({'error': '数据不足，无法进行预测（至少需要10条记录）'})
    
    df = pd.DataFrame([{
        'date': p.price_date,
        'price': p.price
    } for p in prices])
    
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df['days'] = (df['date'] - df['date'].min()).dt.days
    
    X = df[['days']].values
    y = df['price'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    # 预测
    last_day = df['days'].max()
    try:
        f_days = int(forecast_days)
    except:
        f_days = 14
    
    try:
        conf_level = float(confidence)
    except:
        conf_level = 1.96
    
    future_days = [last_day + i for i in range(1, f_days + 1)]
    future_dates = [df['date'].max() + timedelta(days=i) for i in range(1, f_days + 1)]
    
    predictions = model.predict(np.array(future_days).reshape(-1, 1))
    std_dev = df['price'].std()
    
    prediction_results = []
    for i, (pred, date, days_ahead) in enumerate(zip(predictions, future_dates, range(1, f_days + 1))):
        prediction_results.append({
            'days_ahead': days_ahead,
            'prediction_date': date.strftime('%Y-%m-%d'),
            'predicted_price': float(pred),
            'lower_bound': float(pred - conf_level * std_dev),
            'upper_bound': float(pred + conf_level * std_dev)
        })
    
    historical_dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
    historical_prices = df['price'].tolist()
    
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

# ========== 兼容旧路由 ==========

@app.route('/index')
def old_index():
    return redirect(url_for('dashboard'))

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
        return redirect(url_for('variety_list'))
    
    return render_template('add_grain_oil.html', active_page='variety_add')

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
        return redirect(url_for('variety_list'))
    
    return render_template('edit_grain_oil.html', grain_oil=grain_oil)

@app.route('/grain_oil/<int:id>/delete', methods=['POST'])
def delete_grain_oil(id):
    grain_oil = GrainOil.query.get_or_404(id)
    db.session.delete(grain_oil)
    db.session.commit()
    flash('粮油品种删除成功', 'success')
    return redirect(url_for('variety_list'))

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
        return redirect(url_for('price_query'))
    
    grain_oils = GrainOil.query.all()
    return render_template('add_price.html', grain_oils=grain_oils, active_page='price_center')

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
        return redirect(url_for('price_query'))
    
    return render_template('edit_price.html', price_record=price_record)

@app.route('/price/<int:id>/delete', methods=['POST'])
def delete_price(id):
    price_record = PriceRecord.query.get_or_404(id)
    grain_oil_id = price_record.grain_oil_id
    db.session.delete(price_record)
    db.session.commit()
    flash('价格记录删除成功', 'success')
    return redirect(url_for('price_query'))

@app.route('/grain_oil/<int:id>')
def grain_oil_detail(id):
    grain_oil = GrainOil.query.get_or_404(id)
    prices = PriceRecord.query.filter_by(grain_oil_id=id).order_by(PriceRecord.price_date).all()
    return render_template('grain_oil_detail.html', grain_oil=grain_oil, prices=prices)

@app.route('/analysis/<int:grain_oil_id>')
def analysis(grain_oil_id):
    return redirect(url_for('price_forecast', variety_id=grain_oil_id))

# 保留旧API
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
    
    comparison = {
        'current_price': float(df['price'].iloc[-1]),
        'current_date': df.index[-1].strftime('%Y-%m-%d')
    }
    
    if len(df) >= 2:
        comparison['prev_day_price'] = float(df['price'].iloc[-2])
        comparison['prev_day_change'] = float(df['price'].iloc[-1] - df['price'].iloc[-2])
        comparison['prev_day_change_pct'] = float(((df['price'].iloc[-1] - df['price'].iloc[-2]) / df['price'].iloc[-2]) * 100)
    
    week_ago = today - timedelta(days=7)
    week_data = df[df.index <= week_ago]
    if len(week_data) > 0:
        comparison['week_ago_price'] = float(week_data['price'].iloc[-1])
        comparison['week_change'] = float(df['price'].iloc[-1] - week_data['price'].iloc[-1])
        comparison['week_change_pct'] = float(((df['price'].iloc[-1] - week_data['price'].iloc[-1]) / week_data['price'].iloc[-1]) * 100)
    
    month_ago = today - timedelta(days=30)
    month_data = df[df.index <= month_ago]
    if len(month_data) > 0:
        comparison['month_ago_price'] = float(month_data['price'].iloc[-1])
        comparison['month_change'] = float(df['price'].iloc[-1] - month_data['price'].iloc[-1])
        comparison['month_change_pct'] = float(((df['price'].iloc[-1] - month_data['price'].iloc[-1]) / month_data['price'].iloc[-1]) * 100)
    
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
    df['days'] = (df['date'] - df['date'].min()).dt.days
    
    X = df[['days']].values
    y = df['price'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    last_day = df['days'].max()
    future_days = [last_day + 7, last_day + 14, last_day + 30]
    future_dates = [df['date'].max() + timedelta(days=days - last_day) for days in future_days]
    
    predictions = model.predict(np.array(future_days).reshape(-1, 1))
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
    
    historical_dates = df['date'].dt.strftime('%Y-%m-%d').tolist()
    historical_prices = df['price'].tolist()
    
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
    df['price_change'] = df['price'].pct_change() * 100
    
    mean_change = df['price_change'].mean()
    std_change = df['price_change'].std()
    threshold = 2 * std_change
    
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
    init_db()
    app.run(debug=False, port=5000)
