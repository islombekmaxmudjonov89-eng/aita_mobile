import hashlib, os, secrets, sqlite3, string, threading, time
from urllib.parse import urlencode
import numpy as np
from flask import Flask, request, jsonify, make_response
from PIL import Image, ImageOps
import engine

HERE = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(HERE, '.env')
if os.path.exists(env_path):
    with open(env_path, encoding='utf-8') as f:
        for line in f:
            k, eq, v = line.strip().partition('=')
            if eq:
                os.environ.setdefault(k, v)
ENV = os.environ.get

WEB_DAY, TRIAL_MAX, TRIAL_DAYS = 200, 300, 30   # rasm / kun
PLANS = {'oy': (15000, 30), 'yil': (150000, 365), 'web_oy': (5000, 30), 'web_yil': (45000, 365)}  # so'm, kun
LABELS = open(os.path.join(HERE, 'labels.txt'), encoding='utf-8').read().splitlines()

db = sqlite3.connect(os.path.join(HERE, 'aita.db'), check_same_thread=False, isolation_level=None)
lock = threading.Lock()
db.executescript('''
create table if not exists keys(key text primary key, expires real, ip text);
create table if not exists usage(day text, key text, n int, primary key(day,key));
create table if not exists orders(id integer primary key, token text, plan text, amount int,
  key text, status text, click_id text);
create table if not exists trials(who text primary key);''')
def one(sql, *a): return db.execute(sql, a).fetchone()

def new_key():
    abc = string.ascii_letters + string.digits + '-_!@#$%*'
    return 'AITA-' + ''.join(secrets.choice(abc) for _ in range(32))

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
def fail(msg, code): return jsonify(error=msg), code

ALLOWED_ORIGINS = {
    'https://aitamobile.vercel.app',
}

@app.before_request
def handle_preflight():
    if request.method == 'OPTIONS':
        origin = request.headers.get('Origin', '')
        res = make_response('', 204)
        if origin in ALLOWED_ORIGINS:
            res.headers['Access-Control-Allow-Origin'] = origin
            res.headers['Access-Control-Allow-Credentials'] = 'true'
            res.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
            res.headers['Access-Control-Allow-Headers'] = 'Content-Type,X-API-Key,X-Web-Id'
            res.headers['Vary'] = 'Origin'
        return res

@app.after_request
def add_cors_headers(res):
    origin = request.headers.get('Origin', '')
    if origin in ALLOWED_ORIGINS:
        res.headers['Access-Control-Allow-Origin'] = origin
        res.headers['Access-Control-Allow-Credentials'] = 'true'
        res.headers['Vary'] = 'Origin'
    return res

if ENV('RAILWAY_ENVIRONMENT_ID'):   # Railway proksisi ortida haqiqiy IP X-Real-IP da
    inner = app.wsgi_app
    def real_ip(environ, start_response):
        environ['REMOTE_ADDR'] = environ.get('HTTP_X_REAL_IP') or environ.get('REMOTE_ADDR')
        return inner(environ, start_response)
    app.wsgi_app = real_ip
elif ENV('PROXY') == '1':   # tunnel yoki nginx ortida haqiqiy IP
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)

def web_id():
    h = request.headers.get('X-Web-Id', '').strip()
    if h.startswith('WEB-') and len(h) <= 80:
        return h
    v = request.cookies.get('aita', '')
    return v if v.startswith('WEB-') else ''

def used(day, key):
    row = one('select n from usage where day=? and key=?', day, key)
    return row[0] if row else 0

@app.get('/')
def home():
    static_index = os.path.join(app.static_folder or os.path.join(HERE, 'static'), 'index.html')
    if os.path.isfile(static_index):
        res = app.send_static_file('index.html')
    else:
        res = jsonify(status='ok', service='AITA API')
    if not web_id():
        res.set_cookie('aita', 'WEB-' + secrets.token_urlsafe(24), max_age=63072000, httponly=True, samesite='Lax')
    return res

@app.get('/api/me')
def me():
    wid = web_id()
    row = one('select expires from keys where key=?', wid) if wid else None
    day = time.strftime('%Y-%m-%d')
    n = max(used(day, wid) if wid else 0, used(day, 'ip:' + request.remote_addr))
    return jsonify(expires=row[0] if row else None, active=bool(row and row[0] > time.time()),
                   left=max(0, WEB_DAY - n))

@app.post('/api/key/trial')
def trial():
    who = [w for w in (web_id(), 'ip:' + request.remote_addr) if w]
    with lock:
        if any(one('select 1 from trials where who=?', w) for w in who):
            return fail('Bepul sinov faqat bir marta beriladi. API key sotib oling.', 403)
        key = new_key()
        db.execute('insert into keys values(?,?,?)', (key, time.time() + TRIAL_DAYS * 86400, 'trial'))
        for w in who: db.execute('insert into trials values(?)', (w,))
    return jsonify(key=key)

@app.post('/api/analyze')
def analyze():
    key = request.headers.get('X-API-Key', '')
    web = not key
    if web: key = web_id()
    if not key: return fail('Sahifani yangilang (ID topilmadi).', 401)
    row = one('select expires,ip from keys where key=?', key)
    if not web and (not row or row[0] is None or not key.startswith('AITA-')): return fail('API key noto‘g‘ri.', 401)
    paid = bool(row and row[0] is not None)
    if paid and row[0] < time.time(): return fail('Obuna muddati tugadi. Davom etish uchun to‘lov qiling.', 402)
    try:
        im = ImageOps.exif_transpose(Image.open(request.files['image'])).convert('RGB')
        a = np.asarray(ImageOps.fit(im, (96, 96)), np.float32) / 255
    except Exception:
        return fail('Rasm o‘qilmadi.', 400)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if ((np.maximum(r, g) > b * 1.1) & (np.maximum(r, g) > .15)).mean() < .25:
        return fail('Rasmda barg ko‘rinmadi. Bargni yaqinroqdan, yorug‘da oling.', 422)
    day = time.strftime('%Y-%m-%d')
    with lock:
        ids = [key, 'ip:' + request.remote_addr] if web else [key]
        if web and not paid and max(used(day, i) for i in ids) >= WEB_DAY:
            return fail('Bugungi 200 ta bepul tahlil tugadi. Arzon tarif oling yoki ertaga qayting.', 429)
        if not web and row[1] == 'trial' and one('select coalesce(sum(n),0) from usage where key=?', key)[0] >= TRIAL_MAX:
            return fail('Sinovdagi 300 ta rasm tugadi. API key sotib oling.', 429)
        for i in ids[1:]:
            db.execute('insert into usage values(?,?,1) on conflict(day,key) do update set n=n+1', (day, i))
        db.execute('insert into usage values(?,?,1) on conflict(day,key) do update set n=n+1', (day, key))
        p = engine.predict(a)
    top = p.argsort()[::-1][:3]
    return jsonify(sure=bool(p[top[0]] >= .6), results=[{'name': LABELS[i], 'p': round(float(p[i]) * 100, 1)} for i in top])

@app.post('/api/order')
def order():
    data = request.get_json(silent=True) or {}
    if data.get('plan') not in PLANS: return fail('Tarif tanlanmagan.', 400)
    if not all(ENV(x) for x in ('CLICK_SERVICE_ID', 'CLICK_MERCHANT_ID', 'CLICK_SECRET_KEY')):
        return fail('To‘lov hali sozlanmagan (.env).', 503)
    amount, token = PLANS[data['plan']][0], secrets.token_urlsafe(24)
    if data['plan'].startswith('web_'):
        old = web_id()
        if not old: return fail('Sahifani yangilang.', 400)
    else:
        old = str(data.get('key') or '')
        ok = old.startswith('AITA-') and one('select 1 from keys where key=? and expires is not null', old)
        old = old if ok else None
    with lock:
        oid = db.execute('insert into orders(token,plan,amount,key,status) values(?,?,?,?,?)',
                         (token, data['plan'], amount, old, 'new')).lastrowid
    domain = ENV('RAILWAY_PUBLIC_DOMAIN')
    base = ENV('BASE_URL') or ('https://' + domain if domain else request.host_url)
    url = 'https://my.click.uz/services/pay?' + urlencode(dict(service_id=ENV('CLICK_SERVICE_ID'),
        merchant_id=ENV('CLICK_MERCHANT_ID'), amount=amount, transaction_param=oid, return_url=base))
    return jsonify(id=oid, token=token, url=url)

@app.get('/api/order/<int:oid>')
def status(oid):
    row = one('select status,key from orders where id=? and token=?', oid, request.args.get('t', ''))
    if not row: return fail('Buyurtma topilmadi.', 404)
    return jsonify(paid=row[0] == 'paid', key=row[1] if row[0] == 'paid' and row[1].startswith('AITA-') else None)

@app.post('/click/<step>')
def click(step):
    f = request.form
    g = lambda k: f.get(k, '')
    done = step == 'complete'
    def reply(err, note='Success'):
        out = dict(click_trans_id=g('click_trans_id'), merchant_trans_id=g('merchant_trans_id'), error=err, error_note=note)
        out['merchant_confirm_id' if done else 'merchant_prepare_id'] = g('merchant_trans_id')
        return jsonify(out)
    secret = ENV('CLICK_SECRET_KEY')
    raw = (g('click_trans_id') + g('service_id') + (secret or '') + g('merchant_trans_id')
           + (g('merchant_prepare_id') if done else '') + g('amount') + g('action') + g('sign_time'))
    if not secret or not secrets.compare_digest(hashlib.md5(raw.encode()).hexdigest().encode(), g('sign_string').encode()):
        return reply(-1, 'SIGN CHECK FAILED')
    if step not in ('prepare', 'complete') or g('action') != ('1' if done else '0'): return reply(-3, 'Action not found')
    with lock:
        row = one('select plan,amount,key,status,click_id from orders where id=?', g('merchant_trans_id'))
        if not row: return reply(-5, 'Order not found')
        plan, amount, key, state, cid = row
        if float(g('amount') or 0) != amount: return reply(-2, 'Incorrect amount')
        if state == 'paid': return reply(-4, 'Already paid')
        if state == 'cancelled': return reply(-9, 'Cancelled')
        if not done:
            db.execute("update orders set status='prepared', click_id=? where id=?", (g('click_trans_id'), g('merchant_trans_id')))
            return reply(0)
        if state != 'prepared' or cid != g('click_trans_id') or g('merchant_prepare_id') != g('merchant_trans_id'):
            return reply(-6, 'Transaction not found')
        if int(g('error') or 0) < 0:
            db.execute("update orders set status='cancelled' where id=?", (g('merchant_trans_id'),))
            return reply(-9, 'Cancelled')
        add = PLANS[plan][1] * 86400
        if key:
            db.execute('insert or ignore into keys values(?,0,null)', (key,))
            db.execute('update keys set expires=max(expires,?)+?, ip=null where key=?', (time.time(), add, key))
        else:
            key = new_key()
            db.execute('insert into keys values(?,?,null)', (key, time.time() + add))
        db.execute("update orders set status='paid', key=? where id=?", (key, g('merchant_trans_id')))
    return reply(0)

if __name__ == '__main__':
    app.run('0.0.0.0', int(ENV('PORT', 5000)))
