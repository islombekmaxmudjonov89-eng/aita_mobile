import os, re, secrets, sqlite3, threading, time
from contextlib import contextmanager

import numpy as np
from flask import Flask, request, jsonify
from PIL import Image, ImageOps
from werkzeug.exceptions import HTTPException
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

FREE_DAILY = int(ENV('FREE_DAILY', '3'))
TRIAL_DAYS, TRIAL_IMAGES = 30, 300
# tarif: (narx so'm, kun, rasm soni). Web tariflarda rasm soni yo‘q (kunlik bepul limit o‘rniga obuna).
PLANS = {
    'web_oy': (5000, 30, 0),
    'web_yil': (45000, 365, 0),
    'oy': (15000, 30, 3000),
    'yil': (150000, 365, 50000),
}
WEB_ID_RE = re.compile(r'[A-Za-z0-9\-]{8,80}')
with open(os.path.join(HERE, 'labels.txt'), encoding='utf-8') as f:
    LABELS = f.read().splitlines()

DB_PATH = ENV('DB_PATH', 'aita.db')
db = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
lock = threading.Lock()
db.executescript('''
create table if not exists daily_usage(day text, web_id text, n int not null default 0, primary key(day, web_id));
create table if not exists subscriptions(web_id text primary key, expires real not null);
create table if not exists api_keys(key text primary key, web_id text, trial int not null default 0,
  plan text not null, expires real not null, quota int not null, used int not null default 0, created real not null);
create unique index if not exists api_keys_one_trial on api_keys(web_id) where trial = 1;
create table if not exists orders(id integer primary key autoincrement, token text not null, plan text not null,
  amount int not null, web_id text, key text, status text not null default 'new', created real not null);
''')


@contextmanager
def tx():
    with lock:
        db.execute('begin immediate')
        try:
            yield db
            db.execute('commit')
        except BaseException:
            db.execute('rollback')
            raise


def one(sql, *a):
    return db.execute(sql, a).fetchone()


def now():
    return time.time()


def today():
    return time.strftime('%Y-%m-%d')


def new_key():
    return 'aita_' + secrets.token_urlsafe(32)


class ApiError(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.msg, self.code = msg, code


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
UZ_HTTP = {
    400: 'So‘rov noto‘g‘ri.',
    404: 'Topilmadi.',
    405: 'Ruxsat etilmagan metod.',
    413: 'Rasm 8 MB dan katta bo‘lmasligi kerak.',
}


@app.errorhandler(ApiError)
def _api_error(e):
    return jsonify(error=e.msg), e.code


@app.errorhandler(HTTPException)
def _http_error(e):
    return jsonify(error=UZ_HTTP.get(e.code, 'So‘rov noto‘g‘ri.')), e.code


@app.errorhandler(Exception)
def _server_error(e):
    app.logger.exception(e)
    return jsonify(error='Ichki xatolik. Keyinroq urinib ko‘ring.'), 500


@app.before_request
def _preflight():
    if request.method == 'OPTIONS':
        return '', 204


@app.after_request
def _cors(res):
    res.headers['Access-Control-Allow-Origin'] = '*'
    res.headers['Access-Control-Allow-Headers'] = 'Content-Type, X-Web-Id, X-API-Key'
    res.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return res


def web_id(required=True):
    """Veb foydalanuvchi faqat X-Web-Id sarlavhasi orqali aniqlanadi (cookie yo‘q)."""
    h = request.headers.get('X-Web-Id', '')
    if not h:
        if required:
            raise ApiError('Sahifani yangilang (X-Web-Id yo‘q).', 400)
        return None
    if not WEB_ID_RE.fullmatch(h):
        raise ApiError('X-Web-Id noto‘g‘ri formatda.', 400)
    return h


def daily_used(wid):
    row = one('select n from daily_usage where day=? and web_id=?', today(), wid)
    return row[0] if row else 0


def is_active(wid):
    row = one('select expires from subscriptions where web_id=?', wid)
    return bool(row and row[0] > now())


def _prep(img):
    """PIL.Image -> 96x96x3 float (0..1), model kirish formati."""
    return np.asarray(ImageOps.fit(img.convert('RGB'), (96, 96)), np.float32) / 255


def predict(img):
    """PIL.Image -> [{"name": str, "p": int (foiz)}], ehtimoli bo‘yicha kamayish tartibida.
    Model xatosi istisno sifatida ko‘tariladi."""
    probs = engine.predict(_prep(img))
    order = np.argsort(-probs)
    return [{'name': LABELS[i], 'p': int(round(float(probs[i]) * 100))} for i in order]


@app.get('/')
def home():
    return jsonify(status='ok', service='AITA API')


@app.get('/health')
def health():
    return jsonify(ok=True)


@app.get('/api/me')
def me():
    wid = web_id()
    row = one('select expires from subscriptions where web_id=?', wid)
    return jsonify(
        active=is_active(wid),
        expires=int(row[0]) if row else None,
        left=max(0, FREE_DAILY - daily_used(wid)),
    )


@app.post('/api/key/trial')
def trial():
    wid = web_id()
    with tx() as c:
        row = c.execute('select key from api_keys where web_id=? and trial=1', (wid,)).fetchone()
        if row:
            key = row[0]
        else:
            key = new_key()
            t = now()
            c.execute(
                'insert into api_keys(key,web_id,trial,plan,expires,quota,used,created) values(?,?,1,?,?,?,0,?)',
                (key, wid, 'trial', t + TRIAL_DAYS * 86400, TRIAL_IMAGES, t))
    return jsonify(key=key)


@app.post('/api/analyze')
def analyze():
    wid = web_id(required=False)
    key = request.headers.get('X-API-Key', '').strip()
    if key:
        row = one('select expires, quota, used from api_keys where key=?', key)
        if not row:
            raise ApiError('API key noto‘g‘ri.', 401)
        if row[0] < now():
            raise ApiError('API key muddati tugagan. Davom etish uchun to‘lov qiling.', 403)
        if row[2] >= row[1]:
            raise ApiError('API key bo‘yicha rasm limiti tugagan.', 429)
    else:
        wid = web_id()
        if not is_active(wid) and daily_used(wid) >= FREE_DAILY:
            raise ApiError(
                f'Bugungi {FREE_DAILY} ta bepul tahlil tugadi. Obuna oling yoki ertaga qayting.', 429)

    f = request.files.get('image')
    if f is None:
        raise ApiError('Rasm yuborilmadi.', 400)
    try:
        im = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        im.thumbnail((1024, 1024))
    except Exception:
        raise ApiError('Rasm o‘qilmadi.', 400)

    a = _prep(im)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if ((np.maximum(r, g) > b * 1.1) & (np.maximum(r, g) > .15)).mean() < .25:
        raise ApiError('Rasmda barg ko‘rinmadi. Bargni yaqinroqdan, yorug‘da oling.', 422)

    try:
        results = predict(im)
    except Exception:
        app.logger.exception('model failure')
        raise ApiError('Tahlil xizmati vaqtincha ishlamayapti. Keyinroq urinib ko‘ring.', 503)

    with tx() as c:  # faqat muvaffaqiyatli tahlildan keyin hisoblanadi
        if key:
            c.execute('update api_keys set used=used+1 where key=?', (key,))
        else:
            c.execute(
                'insert into daily_usage(day,web_id,n) values(?,?,1) '
                'on conflict(day,web_id) do update set n=n+1', (today(), wid))
    return jsonify(sure=results[0]['p'] >= 60, results=results[:3])


@app.post('/api/order')
def order():
    data = request.get_json(silent=True) or {}
    plan = data.get('plan')
    if plan not in PLANS:
        raise ApiError('Tarif tanlanmagan.', 400)
    amount, days, images = PLANS[plan]
    url_tpl = ENV('PAYMENT_URL', '')
    if not url_tpl:
        raise ApiError('To\'lov tizimi hali ulanmagan.', 503)

    wid, key = None, None
    if plan.startswith('web_'):
        wid = web_id()
    else:
        wid = web_id(required=False)
        raw = data.get('key')
        if raw:
            if not isinstance(raw, str):
                raise ApiError('API key noto‘g‘ri.', 400)
            if not one('select 1 from api_keys where key=?', raw):
                raise ApiError('API key noto‘g‘ri.', 401)
            key = raw

    token = secrets.token_urlsafe(24)
    with tx() as c:
        oid = c.execute(
            'insert into orders(token,plan,amount,web_id,key,status,created) values(?,?,?,?,?,?,?)',
            (token, plan, amount, wid, key, 'new', now())).lastrowid
    url = url_tpl.replace('{order_id}', str(oid)).replace('{amount}', str(amount))
    return jsonify(id=oid, token=token, url=url)


@app.get('/api/order/<int:oid>')
def order_status(oid):
    row = one('select token, status, key from orders where id=?', oid)
    if not row:
        raise ApiError('Buyurtma topilmadi.', 404)
    if not secrets.compare_digest(row[0].encode(), request.args.get('t', '').encode()):
        raise ApiError('Token noto‘g‘ri.', 403)
    paid = row[1] == 'paid'
    return jsonify(paid=paid, key=row[2] if paid else None)


@app.post('/api/payment/webhook')
def webhook():
    expected = ENV('WEBHOOK_SECRET', '')
    got = request.headers.get('X-Webhook-Secret', '')
    if not expected or not secrets.compare_digest(got.encode(), expected.encode()):
        raise ApiError('Ruxsat yo‘q.', 403)
    data = request.get_json(silent=True) or {}
    try:
        oid = int(data.get('order_id'))
        amount = int(data.get('amount'))
    except (TypeError, ValueError):
        raise ApiError('order_id yoki amount noto‘g‘ri.', 400)

    with tx() as c:
        row = c.execute('select plan, status, web_id, key from orders where id=?', (oid,)).fetchone()
        if not row:
            raise ApiError('Buyurtma topilmadi.', 404)
        plan, status, wid, key = row
        if amount != PLANS[plan][0]:
            raise ApiError('Summa tarif narxiga mos emas.', 400)
        if status == 'paid':
            return jsonify(ok=True, already=True)
        _, days, images = PLANS[plan]
        t, add = now(), days * 86400
        if plan.startswith('web_'):
            c.execute(
                'insert into subscriptions(web_id,expires) values(?,?) '
                'on conflict(web_id) do update set expires=max(expires,?)+?',
                (wid, t + add, t, add))
        elif key:
            c.execute(
                'update api_keys set expires=max(expires,?)+?, quota=quota+?, plan=? where key=?',
                (t, add, images, plan, key))
        else:
            key = new_key()
            c.execute(
                'insert into api_keys(key,web_id,trial,plan,expires,quota,used,created) values(?,?,0,?,?,?,0,?)',
                (key, wid, plan, t + add, images, t))
        c.execute("update orders set status='paid', key=? where id=?", (key, oid))
    return jsonify(ok=True)


if __name__ == '__main__':
    app.run('0.0.0.0', int(ENV('PORT', 5000)))

