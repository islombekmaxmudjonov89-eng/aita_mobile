# AITA web
1. `pip install -r requirements.txt`
2. `python app.py` va http://127.0.0.1:5000 ni oching.
3. To'lov: `.env` ga Click Business kalitlarini yozing. Click kabinetida:
   Prepare URL `https://SIZNING-DOMEN/click/prepare`, Complete URL `https://SIZNING-DOMEN/click/complete`.
   Click localhost ga ulana olmaydi: HTTPS domen yoki tunnel kerak, BASE_URL ga shuni yozing.

Tunnel yoki nginx ortida `.env` ga `PROXY=1` qo‘shing.

`.env` faqat lokal uchun va majburiy emas. Serverda (Railway) shu nomlarni env variable qilib kiriting; `PORT` ni Railway o‘zi beradi.

`.env` va `aita.db` faylini hech kimga bermang, GitHub ga yuklamang.
