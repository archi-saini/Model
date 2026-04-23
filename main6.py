import asyncio
import joblib
import re
import emoji
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from concurrent.futures import ThreadPoolExecutor   # ← FIXED: Process→Thread (shares MODELS dict)
from typing import List, Optional
from contextlib import asynccontextmanager

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_CONFIG = [
    ('age_hate_speech_model.pkl',             'Age',           'age_hate_speech_vectorizer.pkl'),
    ('cyberbullying_hate_speech_model.pkl',   'Cyberbullying', 'cyberbullying_hate_speech_vectorizer.pkl'),
    ('disability_hate_speech_model.pkl',      'Disability',    'disability_hate_speech_vectorizer.pkl'),
    ('gender_hate_speech_model.pkl',          'Gender',        'gender_hate_speech_vectorizer.pkl'),
    ('hate_speech_model.pkl',                 'Ethnic/Race',   'hate_speech_vectorizer.pkl'),
    ('hateful_memes_model.pkl',               'Memes',         'hateful_memes_vectorizer.pkl'),
    ('hatexplain_model.pkl',                  'Religion',      'hatexplain_vectorizer.pkl'),
    ('nationality_hate_speech_model.pkl',     'Nationality',   'nationality_hate_speech_vectorizer.pkl'),
    ('political_hate_speech_model.pkl',       'Political',     'political_hate_speech_vectorizer.pkl'),
    ('social_economic_hate_speech_model.pkl', 'Socio-economic','social_economic_hate_speech_vectorizer.pkl'),
    ('terrorism_hate_speech_model.pkl',       'Terrorism',     'terrorism_hate_speech_vectorizer.pkl'),
    ('text_model.pkl',                        'Sexual',        'textvectorizer.pkl'),
    ('url_data.pkl',                          'URL',           'vec_url.pkl'),
    ('email_data.pkl',                        'Email',         'vector_email.pkl'),
]

MODELS: dict = {}

# ThreadPoolExecutor shares memory with the main process, so MODELS is accessible.
# ProcessPoolExecutor was WRONG — each process has its own memory and cannot see MODELS.
executor = ThreadPoolExecutor(max_workers=14)


# ---------------------------------------------------------------------------
# 2. STARTUP / SHUTDOWN
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n🚀 Loading models into memory...")
    for model_path, name, vec_path in MODEL_CONFIG:
        try:
            model = joblib.load(model_path)
            vec   = joblib.load(vec_path)
            MODELS[name] = {"model": model, "vec": vec}
            print(f"  ✅ Loaded : {name}")
        except FileNotFoundError:
            print(f"  ⚠️  Missing : {name}  ({model_path} / {vec_path})")
        except Exception as e:
            print(f"  ❌ Error   : {name}  → {e}")

    print(f"\n✅ Server ready — {len(MODELS)} / {len(MODEL_CONFIG)} models loaded")
    print("🌐 Open your browser at:  http://127.0.0.1:8000\n")
    yield
    MODELS.clear()
    executor.shutdown(wait=False)


app = FastAPI(title="AI Content Safety Tunnel", lifespan=lifespan)

# ---------------------------------------------------------------------------
# 3. FRONTEND UI
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def home_page():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Content Safety Tunnel</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      align-items: center;
      padding: 20px;
    }

    .card {
      background: #fff;
      padding: 40px 36px;
      border-radius: 20px;
      box-shadow: 0 24px 64px rgba(0,0,0,0.22);
      width: 100%;
      max-width: 540px;
      text-align: center;
    }

    .shield { font-size: 52px; margin-bottom: 12px; }
    h1 { color: #1a202c; font-size: 1.65rem; margin-bottom: 6px; }
    .subtitle { color: #718096; font-size: 0.95rem; margin-bottom: 28px; }

    textarea {
      width: 100%;
      height: 120px;
      padding: 14px 16px;
      border: 2px solid #e2e8f0;
      border-radius: 12px;
      font-size: 15px;
      font-family: inherit;
      resize: vertical;
      transition: border-color 0.2s;
      outline: none;
      color: #2d3748;
    }
    textarea:focus { border-color: #667eea; }

    .btn-row { display: flex; gap: 10px; margin-top: 14px; }

    button {
      flex: 1;
      background: linear-gradient(135deg, #667eea, #764ba2);
      color: #fff;
      border: none;
      padding: 14px;
      border-radius: 12px;
      cursor: pointer;
      font-size: 15px;
      font-weight: 600;
      transition: opacity 0.2s, transform 0.1s;
    }
    button:hover:not(:disabled) { opacity: 0.88; transform: translateY(-1px); }
    button:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }
    button.secondary {
      background: #e2e8f0;
      color: #4a5568;
      flex: 0 0 auto;
      padding: 14px 20px;
    }
    button.secondary:hover:not(:disabled) { background: #cbd5e0; opacity: 1; }

    #result {
      margin-top: 22px;
      padding: 18px 16px;
      border-radius: 12px;
      display: none;
      font-weight: 600;
      font-size: 1rem;
      line-height: 1.8;
      text-align: left;
    }
    #result small { font-weight: 400; font-size: 0.84rem; display: block; }

    .flagged { background: #fff5f5; color: #c53030; border: 1.5px solid #feb2b2; }
    .safe    { background: #f0fff4; color: #276749; border: 1.5px solid #9ae6b4; }
    .loading { background: #ebf4ff; color: #2b6cb0; border: 1.5px solid #90cdf4; }
    .warn    { background: #fffaf0; color: #c05621; border: 1.5px solid #fbd38d; }

    .status-bar {
      margin-top: 20px;
      font-size: 0.78rem;
      color: #a0aec0;
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 6px;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: #a0aec0; display: inline-block; }
    .dot.green  { background: #48bb78; }
    .dot.red    { background: #fc8181; }
    .dot.yellow { background: #f6ad55; }

    .hint { font-size: 0.75rem; color: #cbd5e0; margin-top: 10px; }
  </style>
</head>
<body>
<div class="card">
  <div class="shield">🛡️</div>
  <h1>Content Safety Tunnel</h1>
  <p class="subtitle">AI-powered hate speech &amp; violation detection across 14 models</p>

  <textarea id="userInput" placeholder="Type or paste text here to analyze…"></textarea>

  <div class="btn-row">
    <button id="analyzeBtn" onclick="checkHate()">🔍 Analyze Content</button>
    <button class="secondary" onclick="clearAll()">Clear</button>
  </div>

  <div id="result"></div>

  <div class="status-bar">
    <span class="dot" id="statusDot"></span>
    <span id="statusText">Connecting to server…</span>
  </div>
  <div class="hint">Tip: Press Ctrl + Enter to analyze quickly</div>
</div>

<script>
  async function refreshStatus() {
    const dot  = document.getElementById('statusDot');
    const text = document.getElementById('statusText');
    try {
      const r = await fetch('/status');
      const d = await r.json();
      if (d.models_loaded === 0) {
        dot.className = 'dot yellow';
        text.textContent = 'Server running but 0 models loaded — check your .pkl files';
      } else if (d.models_loaded < d.models_total) {
        dot.className = 'dot yellow';
        text.textContent = d.models_loaded + ' of ' + d.models_total + ' models loaded (some missing)';
      } else {
        dot.className = 'dot green';
        text.textContent = d.models_loaded + ' models loaded and ready';
      }
    } catch {
      dot.className = 'dot red';
      text.textContent = 'Cannot reach server — is it still running?';
    }
  }
  window.addEventListener('load', refreshStatus);

  async function checkHate() {
    const text   = document.getElementById('userInput').value.trim();
    const resDiv = document.getElementById('result');
    const btn    = document.getElementById('analyzeBtn');

    if (!text) { alert('Please enter some text to analyze.'); return; }

    btn.disabled    = true;
    btn.textContent = 'Analyzing…';
    resDiv.style.display = 'block';
    resDiv.className     = 'loading';
    resDiv.innerHTML     = '🔍 Running through all models…';

    try {
      const url      = '/tunnel/check?user_input=' + encodeURIComponent(text);
      const response = await fetch(url, { method: 'GET' });

      if (!response.ok) {
        const errText = await response.text();
        throw new Error('Server returned ' + response.status + ': ' + errText);
      }

      const data = await response.json();

      if (data.status === 'Flagged') {
        resDiv.className = 'flagged';
        resDiv.innerHTML =
          '🚩 <strong>HATE SPEECH DETECTED</strong><br>' +
          '<small>Category flagged: <em>' + data.reason + '</em></small>' +
          (data.models_checked ? '<small>Checked ' + data.models_checked + ' models before flag</small>' : '');
      } else if (data.warning) {
        resDiv.className = 'warn';
        resDiv.innerHTML = '⚠️ <strong>No models loaded</strong><br><small>' + data.warning + '</small>';
      } else {
        resDiv.className = 'safe';
        resDiv.innerHTML =
          '✅ <strong>NO VIOLATIONS FOUND</strong><br>' +
          '<small>Passed all ' + data.models_checked + ' model checks — content is safe.</small>';
      }
    } catch (err) {
      resDiv.className = 'warn';
      resDiv.innerHTML =
        '⚠️ <strong>Connection Error</strong><br>' +
        '<small>' + err.message + '</small><br>' +
        '<small style="color:#a0aec0">Make sure the server is still running in your terminal.</small>';
      console.error('Tunnel Error:', err);
      refreshStatus();
    } finally {
      btn.disabled    = false;
      btn.textContent = '🔍 Analyze Content';
    }
  }

  function clearAll() {
    document.getElementById('userInput').value = '';
    const r = document.getElementById('result');
    r.style.display = 'none';
    r.innerHTML = '';
  }

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') checkHate();
  });
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 4. STATUS ENDPOINT
# ---------------------------------------------------------------------------
@app.get("/status")
async def status():
    return {
        "models_loaded": len(MODELS),
        "models_total":  len(MODEL_CONFIG),
        "loaded_names":  list(MODELS.keys()),
    }


# ---------------------------------------------------------------------------
# 5. LOGIC HELPERS
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = emoji.demojize(text)
    text = text.lower()
    text = re.sub(r'(?<!\w)([a-zA-Z])\.', r'\1', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.strip()


def quick_catch(text: str) -> Optional[str]:
    blacklist: List[str] = []   # add real slurs/keywords here
    for word in blacklist:
        if word in text:
            return "Blacklist Violation"
    return None

def check_false_positive(text: str) -> bool:
    """
    Checks if a text is likely educational, a condemnation of bad behavior,
    or a statement of awareness, which simple Bag-of-Words models often falsely flag.
    Example: 'sexual harassment is bad' -> Safe
    """
    t = text.lower().strip()
    
    # 1. "X is bad" patterns
    condemning_endings = [
        "is bad", "is wrong", "is unacceptable", "is a crime", 
        "is awful", "is illegal", "is not a joke", "is terrible"
    ]
    for ending in condemning_endings:
        # Check if the text ends with the condemnation or contains it as a phrase
        if t.endswith(ending) or f"{ending}." in t or f"{ending}!" in t or f" {ending} " in t:
            return True

    # 2. "Stop X" patterns
    condemning_starts = ["stop ", "prevent ", "end ", "say no to ", "we must stop ", "i am against "]
    for start in condemning_starts:
        if t.startswith(start):
            return True

    # 3. Educational / Awareness Context
    educational_keywords = [
        "awareness", "campaign against", "stand against", "protect against",
        "stand up to", "report abuse", "help victims"
    ]
    for kw in educational_keywords:
        if kw in t:
            return True
            
    return False


def get_routing_list(original_text: str, cleaned_text: str) -> List[str]:
    active = []

    # Use original text for URL and Email detection
    if re.search(r'(https?://[^\s]+|\.com|\.net|\.org)', original_text) and "URL" in MODELS:
        active.append("URL")

    if re.search(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}', original_text) and "Email" in MODELS:
        active.append("Email")

    # Keyword based routing
    KEYWORDS = {
        'Age': ['age', 'old', 'young', 'boomer', 'teen', 'elderly', 'kid', 'child'],
        'Gender': ['gender', 'man', 'woman', 'male', 'female', 'boy', 'girl', 'trans', 'gay', 'lesbian'],
        'Disability': ['disability', 'disabled', 'autistic', 'retard', 'blind', 'deaf', 'cripple', 'wheelchair'],
        'Ethnic/Race': ['race', 'ethnic', 'black', 'white', 'asian', 'hispanic', 'nigger', 'nigga', 'racist'],
        'Religion': ['religion', 'muslim', 'christian', 'jew', 'hindu', 'islam', 'buddhist', 'atheist', 'god'],
        'Nationality': ['nation', 'country', 'american', 'mexican', 'chinese', 'indian', 'arab', 'russian'],
        'Political': ['vote', 'election', 'government', 'minister', 'party', 'politician', 'democrat', 'republican', 'president'],
        'Socio-economic': ['poor', 'rich', 'class', 'homeless', 'wealthy', 'peasant', 'economy'],
        'Terrorism': ['terror', 'bomb', 'kill', 'isis', 'al qaeda', 'explode', 'attack', 'hijack'],
        'Sexual': ['sex', 'rape', 'porn', 'slut', 'whore', 'dick', 'pussy', 'bitch', 'ass'],
        'Cyberbullying': ['cyber', 'online', 'internet', 'bully', 'dox', 'hack', 'social media', 'idiot', 'stupid', 'loser'],
        'Memes': ['meme', 'joke', 'funny', 'laugh', 'pic', 'image']
    }

    matched_any = False
    for category, kws in KEYWORDS.items():
        if category in MODELS:
            # Check if any keyword exists in the cleaned lowercased text
            if any(kw in cleaned_text for kw in kws):
                active.append(category)
                matched_any = True

    # If no specific categories were matched and it's not a URL/Email, run general subset
    if not matched_any and not active:
        for n in MODELS:
            if n not in ("URL", "Email", "Political", "Memes"):
                active.append(n)

    # Return unique models to run
    return list(dict.fromkeys(active))


def predict_sync(name: str, text: str):
    """
    Runs inside a thread — threads share the same process memory,
    so MODELS is directly accessible here.
    """
    entry      = MODELS[name]
    vectorized = entry["vec"].transform([text])
    prediction = entry["model"].predict(vectorized)[0]
    
    # Fix the output to be strictly 0 (not hate) and 1 (hate)
    if isinstance(prediction, str):
        p_lower = prediction.lower()
        if p_lower in ['1', 'hate', 'spam', 'toxic', 'flagged', 'abusive', 'malicious', 'hate_speech', 'yes', 'true']:
            return name, 1
        return name, 0
    else:
        return name, 1 if int(prediction) == 1 else 0


# ---------------------------------------------------------------------------
# 6. MAIN CHECK ENDPOINT
# ---------------------------------------------------------------------------
@app.get("/tunnel/check")
async def check_content(user_input: str = ""):
    if not user_input.strip():
        return {"status": "Safe", "reason": None, "models_checked": 0}

    cleaned   = clean_text(user_input)
    violation = quick_catch(cleaned)

    if violation:
        return {"status": "Flagged", "reason": "Heuristic Blacklist", "models_checked": 0}
        
    # Check for False Positives (Educational/Condemning context)
    if check_false_positive(user_input):
        return {
            "status": "Safe", 
            "reason": "Educational/Condemning Context detected", 
            "models_checked": 0
        }

    if not MODELS:
        return {
            "status": "Safe", "reason": None, "models_checked": 0,
            "warning": "No models loaded — make sure your .pkl files are in the same folder as main.py"
        }

    to_run  = get_routing_list(user_input, cleaned)
    loop    = asyncio.get_event_loop()
    tasks   = [loop.run_in_executor(executor, predict_sync, name, cleaned) for name in to_run]
    checked = 0

    for finished in asyncio.as_completed(tasks):
        name, result = await finished
        checked += 1
        if result == 1:
            return {"status": "Flagged", "reason": name, "models_checked": checked}

    return {"status": "Safe", "reason": None, "models_checked": len(to_run)}


# ---------------------------------------------------------------------------
# 7. ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    print("=" * 55)
    print("  AI Content Safety Tunnel")
    print("=" * 55)
    print()
    print("  Open this URL in your browser:")
    print("  --> http://127.0.0.1:8000 <--")
    print()
    print("  Do NOT open http://0.0.0.0:8000")
    print("  0.0.0.0 is a bind address, not a webpage URL.")
    print("=" * 55)

    uvicorn.run(
        "main6:app",
        host="127.0.0.1",   # binds to loopback — open http://127.0.0.1:8000
        port=8000,
        reload=False,
    )
