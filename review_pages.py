"""The two test pages of the demo: /stt (speech -> text) and /tts (text -> speech).

They let reviewers judge each model on its own, without the LLM in between, and give a final
verdict. agent_demo.py serves them; nothing here needs to be run directly.

Colors and the consent screen are taken from the main page (PAGE in agent_demo.py), so the text
people agree to exists only once.
"""

# Shown next to each voice. production=False keeps a voice out of the approval list.
LICENSES = {
    "mms": {"note": "Faqat sinov uchun: litsenziyasi notijorat (CC-BY-NC)", "production": False},
    "girl": {"note": "Ovoz: MuzaffarSharofitdinov (Hugging Face), CC BY 4.0", "production": True},
    # CC BY 4.0 asks for this credit wherever the voice is used
    "gapiring": {"note": "Ovoz: Gapiring by Gapi (https://gapi.uz), Kyutai Pocket TTS asosida, CC BY 4.0",
                 "production": True},
    "indextts": {"note": "Litsenziya: bilibili (tijorat uchun shartlari bor)", "production": True},
}
UNKNOWN = {"note": "Litsenziyasi tekshirilmagan", "production": False}


def voice_info(name: str) -> dict:
    family = name.split("-")[0]
    return LICENSES.get(family if family in ("indextts", "gapiring") else name, UNKNOWN)


NAV = """<nav class="nav"><a href="/" id="nav-agent">Yordamchi</a><a href="/stt">Nutqdan matnga (STT)</a>
  <a href="/tts">Matndan nutqqa (TTS)</a></nav>"""

NAV_CSS = """
  .nav { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px; }
  .nav a { padding:6px 14px; border-radius:999px; border:1px solid var(--line); background:var(--card);
           color:var(--ink); text-decoration:none; font-size:.9rem; }
  .nav a[aria-current] { background:var(--accent); color:var(--accent-ink); border-color:transparent; }
"""

CSS = """
  main { padding-bottom:60px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px;
          margin-bottom:14px; display:flex; flex-direction:column; gap:10px; }
  .card h2 { font-size:1.05rem; margin:0; }
  .card p { margin:0; }
  .muted { color:var(--muted); font-size:.86rem; }
  .heard { font-size:1.12rem; overflow-wrap:anywhere; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .pickv { display:inline-flex; align-items:center; gap:4px; margin-right:12px; }
  .voice { border-top:1px solid var(--line); padding-top:10px; display:flex; flex-direction:column; gap:8px; }
  audio { width:100%; height:40px; }
  textarea { width:100%; min-height:84px; padding:10px 12px; border-radius:10px; border:1px solid var(--line);
             background:var(--bg); color:var(--ink); font:inherit; resize:vertical; }
  select { padding:8px 10px; border-radius:10px; border:1px solid var(--line); background:var(--bg);
           color:var(--ink); font:inherit; }
  .btn.main { background:var(--accent); color:var(--accent-ink); border-color:transparent; font-weight:600; }
  .btn.rec { background:var(--rec); color:#fff; border-color:transparent; }
  .btn.on { background:var(--accent); color:var(--accent-ink); border-color:transparent; }
  .btn.small { padding:5px 12px; font-size:.86rem; white-space:normal; text-align:left; }
  .btn:disabled { opacity:.5; cursor:wait; }
  .btn:focus-visible, textarea:focus-visible, select:focus-visible, .nav a:focus-visible {
    outline:3px solid var(--accent); outline-offset:2px; }
  .state { min-height:1.4em; color:var(--muted); font-size:.9rem; }
"""

COMMON_JS = r"""
const $ = id => document.getElementById(id);
const store = { get(k) { try { return localStorage.getItem(k) || ''; } catch (e) { return ''; } },
                set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} } };
let who = '', code = '', info = {voices: [], voice_info: {}};
const headers = extra => ({'X-Code': code, 'X-Consent': '1', 'X-Name': encodeURIComponent(who), ...extra});

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  if (tag === 'button') e.type = 'button';
  return e;
}

async function post(path, body, extra) {
  let r;
  try { r = await fetch(path, {method: 'POST', body, headers: headers(extra || {})}); }
  catch (e) { throw new Error('Serverga ulanib bo\'lmadi'); }
  let out = {};
  try { out = await r.json(); } catch (e) {}
  if (!r.ok) throw new Error(out.error || (r.status === 413 ? 'Fayl juda katta.' : 'Xatolik yuz berdi.'));
  return out;
}
const postJson = (path, obj) => post(path, JSON.stringify(obj), {'Content-Type': 'application/json'});

// Runs a save and shows the outcome next to the button.
async function save(path, obj, out) {
  out.textContent = 'Saqlanmoqda...';
  try { await postJson(path, obj); out.textContent = 'Saqlandi. Rahmat!'; return true; }
  catch (e) { out.textContent = e.message; return false; }
}

$('who').value = store.get('who'); $('code').value = store.get('code');
$('gateform').onsubmit = async e => {
  e.preventDefault();
  who = $('who').value.trim(); code = $('code') ? $('code').value.trim() : '';
  if (!who || !$('agree').checked) return;
  $('gateerr').textContent = '';
  try { await post('/check'); } catch (err) { $('gateerr').textContent = err.message; return; }
  store.set('who', who); store.set('code', code);
  $('gate').remove();
};

const ready = fetch('/info').then(r => r.json()).then(m => {
  info = m;
  if (!m.code) $('codewrap').remove();
  if (!m.llm) $('nav-agent').remove();
});
ready.catch(() => { $('gateerr').textContent = 'Serverga ulanib bo\'lmadi'; });

// The final verdict. getVoice() returns the chosen voice on the TTS page, '' on the STT page.
function verdict(part, getVoice) {
  const send = async (value, question) => {
    const voice = getVoice();
    if (part === 'tts' && value === 'approve' && !voice) {
      $('v-state').textContent = 'Tasdiqlash uchun ovozni tanlang.'; return;
    }
    if (!confirm(question)) return;
    await save('/verdict', {part, verdict: value, voice, comment: $('v-note').value.trim()}, $('v-state'));
  };
  $('v-yes').onclick = () => send('approve', 'Ishlab chiqarishda (production) ishlatish uchun tasdiqlaysizmi?');
  $('v-no').onclick = () => send('reject', '"Hali tayyor emas" deb saqlansinmi?');
}
"""

VERDICT = """<section class="card"><h2>Yakuniy xulosa</h2>
  <p class="muted">Sinab bo'lganingizdan keyin qaroringizni bildiring. Ismingiz, sana va model versiyasi
     saqlanadi. Qaroringizni keyin o'zgartirsangiz, oxirgisi hisobga olinadi.</p>
  <p>%s</p>
  <textarea id="v-note" maxlength="1000" aria-label="Izoh" placeholder="Izoh: nima yaxshi, nimani tuzatish kerak?"></textarea>
  <div class="row"><button class="btn main" type="button" id="v-yes">Tasdiqlayman</button>
    <button class="btn" type="button" id="v-no">Hali tayyor emas</button></div>
  <div class="state" id="v-state" role="status"></div></section>"""

STT_MAIN = """
  <h1>Nutqdan matnga (STT)</h1>
  <p class="sub">O'zbekcha gapiring yoki audio fayl yuklang. Model eshitganini matnga aylantiradi.</p>
  <section class="card">
    <div class="row"><button class="btn main" type="button" id="rec">Yozishni boshlash</button>
      <button class="btn" type="button" id="pick">Audio fayl yuklash</button>
      <input type="file" id="file" accept="audio/*,.m4a,.ogg,.oga,.opus,.amr,.webm,.flac" hidden></div>
    <div class="state" id="state" role="status">Tayyor</div>
    <p class="muted">Eng ko'pi 5 daqiqa, 25 MB. Yuklangan fayllar ham serverda saqlanadi: mijozlar
       suhbatini faqat ruxsat bo'lsa yuklang.</p>
  </section>
  <div id="results"></div>
""" + VERDICT % 'Model: <b id="model"></b>'

STT_JS = r"""
const MAX_S = 290;
let recorder = null, count = 0;
ready.then(() => { $('model').textContent = info.asr; });
verdict('stt', () => '');

function state(t) { $('state').textContent = t; }
function setBusy(b) { $('rec').disabled = $('pick').disabled = b; }

async function recognize(blob, ext) {
  if (!blob.size) { state('Yozuv bo\'sh. Qaytadan urinib ko\'ring.'); return; }
  if (blob.size > 25 * 1024 * 1024) { state('Fayl juda katta (25 MB dan oshmasin).'); return; }
  setBusy(true); state('Matnga aylantirilmoqda...');
  try {
    const r = await post('/stt-test', blob, {'Content-Type': blob.type || 'application/octet-stream', 'X-Ext': ext});
    show(r, blob); state('Tayyor');
  } catch (e) { state(e.message); }
  setBusy(false);
}

function show(r, blob) {
  const card = el('section', 'card'), audio = el('audio');
  audio.controls = true; audio.src = URL.createObjectURL(blob);
  const good = el('button', 'btn small', 'Hammasi to\'g\'ri'), bad = el('button', 'btn small', 'Xato bor');
  const fix = el('div'), box = el('textarea'), done = el('button', 'btn small', 'Tuzatishni saqlash');
  const out = el('span', 'muted');
  box.value = r.text; box.maxLength = 10000; box.setAttribute('aria-label', 'Aslida nima deyilgan');
  fix.append(el('p', 'muted', 'Matnni aslida aytilganidek tuzating:'), box, done); fix.hidden = true;
  good.onclick = () => { good.classList.add('on'); bad.classList.remove('on'); fix.hidden = true;
                         save('/feedback', {id: r.id, rating: 'good', correct: r.text}, out); };
  bad.onclick = () => { bad.classList.add('on'); good.classList.remove('on'); fix.hidden = false;
                        save('/feedback', {id: r.id, rating: 'bad', correct: ''}, out); };
  done.onclick = () => save('/feedback', {id: r.id, rating: 'bad', correct: box.value.trim()}, out);
  const row = el('div', 'row');
  if (r.text) row.append(good);
  row.append(bad, out);
  card.append(el('h2', '', 'Sinov ' + (++count)), audio,
              el('p', 'heard', r.text || '(hech narsa tanilmadi)'),
              el('p', 'muted', `Audio ${r.timings.audio} s, ishlov berish ${r.timings.asr} s`), row, fix);
  $('results').prepend(card);
}

$('pick').onclick = () => $('file').click();
$('file').onchange = () => {
  const f = $('file').files[0];
  if (f) recognize(f, (f.name.match(/\.(\w+)$/) || ['', ''])[1].toLowerCase());
  $('file').value = '';
};

$('rec').onclick = async () => {
  if (recorder) { if (recorder.state === 'recording') recorder.stop(); return; }
  if (!navigator.mediaDevices) { state('Mikrofon faqat https yoki localhost orqali ishlaydi.'); return; }
  let stream;
  $('rec').disabled = true;
  try { stream = await navigator.mediaDevices.getUserMedia(
          {audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true}}); }
  catch (e) { state('Mikrofonga ruxsat berilmadi. Brauzer sozlamalarini tekshiring.'); return; }
  finally { $('rec').disabled = false; }
  const chunks = [], began = Date.now(), rec = recorder = new MediaRecorder(stream);
  const timer = setInterval(() => {
    const s = Math.round((Date.now() - began) / 1000);
    state(`Yozilmoqda... ${s} s`);
    if (s >= MAX_S && rec.state === 'recording') rec.stop();
  }, 500);
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    clearInterval(timer); recorder = null;
    stream.getTracks().forEach(t => t.stop());
    $('rec').classList.remove('rec'); $('rec').textContent = 'Yozishni boshlash';
    recognize(new Blob(chunks, {type: rec.mimeType || 'audio/webm'}), '');
  };
  rec.start();
  $('pick').disabled = true;
  $('rec').classList.add('rec'); $('rec').textContent = 'To\'xtatish va yuborish';
  state('Yozilmoqda...');
};
"""

SAMPLES = [
    "Assalomu alaykum, sizga qanday yordam bera olaman?",
    "Buyurtmangiz ertaga soat 12 gacha yetkazib beriladi.",
    "Bu hafta kartangizga 292 000 so'm bonus tushadi. Yana savolingiz bormi?",
    "Kechirasiz, savolingizni tushunmadim. Iltimos, qaytadan ayting.",
]

TTS_MAIN = """
  <h1>Matndan nutqqa (TTS)</h1>
  <p class="sub">Matn yozing, ovozlarni tanlang va ularni eshitib, solishtiring.</p>
  <section class="card">
    <textarea id="text" maxlength="500" aria-label="O'qiladigan matn">""" + SAMPLES[0] + """</textarea>
    <div class="row" id="samples">""" + "".join(
        f'<button class="btn small" type="button">{s}</button>' for s in SAMPLES) + """</div>
    <p class="muted">Qaysi ovozlarda o'qilsin? Har bir ovoz bir necha soniya oladi.</p>
    <div class="row" id="pick"></div>
    <div class="row"><button class="btn main" type="button" id="go">Tanlangan ovozlarda o'qish</button></div>
    <div class="state" id="state" role="status">Tayyor</div>
  </section>
  <div id="results"></div>
""" + VERDICT % """<label>Tanlangan ovoz: <select id="v-voice"></select></label>
     <span class="muted" id="v-skip"></span>"""

TTS_JS = r"""
ready.then(() => {
  const ok = info.voices.filter(v => info.voice_info[v].production);
  const skipped = info.voices.filter(v => !ok.includes(v));
  $('v-voice').append(new Option('tanlang', ''));
  for (const v of ok) $('v-voice').append(new Option(v, v));
  if (skipped.length) $('v-skip').textContent = 'Litsenziyasi sababli tasdiqlab bo\'lmaydi: ' + skipped.join(', ');
  // Gapiring has many manners (gapiring-f1-serious, ...): only the base voices are ticked at first,
  // so one sentence does not keep the server busy for a minute.
  for (const v of info.voices) {
    const label = el('label', 'pickv'), box = el('input');
    box.type = 'checkbox'; box.value = v; box.checked = v.split('-').length <= 2;
    label.append(box, ' ' + v); $('pick').append(label);
  }
});
verdict('tts', () => $('v-voice').value);
for (const b of $('samples').children) b.onclick = () => { $('text').value = b.textContent; };

function voiceRow(v) {
  const box = el('div', 'voice'), head = el('div', 'row'), body = el('div', 'muted', 'Navbatda...');
  head.append(el('b', '', v), el('span', 'muted', info.voice_info[v].note));
  box.append(head, body);
  return {box, fail(msg) { body.textContent = msg; }, done(r) {
    const audio = el('audio'); audio.controls = true; audio.src = 'data:audio/wav;base64,' + r.audio;
    // one voice at a time, otherwise they talk over each other
    audio.onplay = () => document.querySelectorAll('audio').forEach(a => { if (a !== audio) a.pause(); });
    const marks = el('div', 'row'), note = el('textarea'), out = el('span', 'muted'); let score = '';
    note.maxLength = 1000; note.style.minHeight = '44px';
    note.placeholder = 'Izoh: robotga o\'xshaydimi, qaysi so\'z noto\'g\'ri aytildi?';
    note.setAttribute('aria-label', 'Izoh: ' + v);
    const send = () => { if (score || note.value.trim())
      save('/feedback', {id: r.id, rating: score, comment: note.value.trim()}, out); };
    marks.append(el('span', 'muted', 'Baho (5 = eng yaxshi):'));
    const buttons = ['1', '2', '3', '4', '5'].map(n => {
      const b = el('button', 'btn small', n);
      b.setAttribute('aria-label', `${v}: ${n} baho`);
      b.onclick = () => { score = n; buttons.forEach(x => x.classList.toggle('on', x === b)); send(); };
      return b;
    });
    marks.append(...buttons, out); note.onchange = send;
    body.replaceWith(audio, el('span', 'muted', `Audio ${r.timings.audio} s, tayyorlash ${r.timings.tts} s`),
                     marks, note);
  }};
}

$('go').onclick = async () => {
  const text = $('text').value.trim();
  if (!text) { $('state').textContent = 'Avval matn yozing.'; return; }
  $('go').disabled = true;
  const card = el('section', 'card'); card.append(el('p', 'heard', text));
  const chosen = [...$('pick').querySelectorAll('input:checked')].map(b => b.value);
  if (!chosen.length) { $('state').textContent = 'Kamida bitta ovozni tanlang.'; $('go').disabled = false; return; }
  const rows = chosen.map(v => [v, voiceRow(v)]);
  rows.forEach(([, row]) => card.append(row.box));
  $('results').prepend(card);
  for (const [v, row] of rows) {
    $('state').textContent = `Tayyorlanmoqda: ${v}...`; row.fail('Tayyorlanmoqda...');
    try { row.done(await postJson('/tts-test', {text, voice: v})); } catch (e) { row.fail(e.message); }
  }
  $('state').textContent = 'Tayyor'; $('go').disabled = false;
};
"""


def build_pages(main_page: str) -> dict:
    """{"/stt": html, "/tts": html}, with the colors and the consent screen of the main page."""
    style = main_page.split("<style>", 1)[1].split("</style>", 1)[0]
    gate = main_page[main_page.index('<div id="gate">'):main_page.index("<main>")]

    def page(path, title, body, js):
        nav = NAV.replace(f'href="{path}"', f'href="{path}" aria-current="page"')
        return (f'<!doctype html>\n<html lang="uz">\n<head>\n<meta charset="utf-8">\n'
                f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{title}</title>\n'
                f'<style>{style}{CSS}</style>\n</head>\n<body>\n{gate}<main>{nav}{body}</main>\n'
                f'<script>{COMMON_JS}{js}</script>\n</body>\n</html>\n')

    return {"/stt": page("/stt", "STT sinovi", STT_MAIN, STT_JS),
            "/tts": page("/tts", "TTS sinovi", TTS_MAIN, TTS_JS)}
