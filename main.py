"""
====================================================================
  SHOH AI AGENT STUDIO — 3-Faylli To'liq AI Agent Web Sayti
  (Arena.ai Agent Mode uslubida: Chat + Tools + Workspace + Preview)
====================================================================
  Fayllar: main.py, index.html, requirements.txt
  Render Start: uvicorn main:app --host 0.0.0.0 --port $PORT
  Env (ixtiyoriy): GEMINI_API_KEY yoki GROQ_API_KEY
====================================================================
"""

import asyncio
import datetime
import json
import os
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

try:
    import edge_tts
    HAS_EDGE_TTS = True
except Exception:
    HAS_EDGE_TTS = False

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BASE_DIR / "workspace_files"
WORKSPACE_DIR.mkdir(exist_ok=True)
CONFIG_FILE = BASE_DIR / "agent_config.json"

DEFAULT_CONFIG = {
    "site_name": "ShohAI Studio",
    "provider": "gemini" if os.getenv("GEMINI_API_KEY") else ("groq" if os.getenv("GROQ_API_KEY") else "none"),
    "api_key": os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY") or "",
    "voice": "uz-UZ-SardorNeural",
}

VOICES = {
    "uz-male": "uz-UZ-SardorNeural",
    "uz-female": "uz-UZ-MadinaNeural",
    "en-male": "en-GB-RyanNeural",
    "en-female": "en-US-AriaNeural",
    "ru-male": "ru-RU-DmitryNeural",
}

SESSIONS: Dict[str, List[Dict[str, Any]]] = {}
GROQ_MODELS_CACHE: Dict[str, List[str]] = {}
ACTIVE_GROQ_MODEL: str = ""

GROQ_PREF_ORDER = [
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
GROQ_SKIP_KEYWORDS = ("whisper", "guard", "tts", "orpheus", "embed", "safeguard", "compound", "playai")


async def get_groq_chat_models(client: httpx.AsyncClient, key: str) -> List[str]:
    if key in GROQ_MODELS_CACHE and GROQ_MODELS_CACHE[key]:
        return GROQ_MODELS_CACHE[key]
    available: List[str] = []
    try:
        mr = await client.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        if mr.status_code == 200:
            for item in mr.json().get("data", []):
                mid = item.get("id", "")
                if mid and not any(bad in mid.lower() for bad in GROQ_SKIP_KEYWORDS):
                    available.append(mid)
    except Exception:
        pass

    ordered = [m for m in GROQ_PREF_ORDER if m in available]
    for m in available:
        if m not in ordered:
            ordered.append(m)
    if not ordered:
        ordered = list(GROQ_PREF_ORDER)
    GROQ_MODELS_CACHE[key] = ordered
    return ordered


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    if not cfg.get("api_key"):
        if os.getenv("GEMINI_API_KEY"):
            cfg["provider"] = "gemini"
            cfg["api_key"] = os.getenv("GEMINI_API_KEY", "")
        elif os.getenv("GROQ_API_KEY"):
            cfg["provider"] = "groq"
            cfg["api_key"] = os.getenv("GROQ_API_KEY", "")
    return cfg


def save_config(cfg: Dict[str, Any]):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_ws_path(filename: str) -> Path:
    clean = re.sub(r"[^A-Za-z0-9_\-\.]", "_", os.path.basename(filename or "file.txt")).strip("._")
    if not clean:
        clean = "output.txt"
    return WORKSPACE_DIR / clean


def list_workspace_files() -> List[Dict[str, Any]]:
    items = []
    for p in sorted(WORKSPACE_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file():
            ext = p.suffix.lower()
            ftype = "code"
            if ext in (".html", ".htm"):
                ftype = "html"
            elif ext in (".png", ".jpg", ".jpeg", ".webp", ".svg"):
                ftype = "image"
            elif ext in (".mp3", ".wav", ".ogg"):
                ftype = "audio"
            elif ext in (".md", ".txt"):
                ftype = "text"
            items.append({
                "name": p.name,
                "size": p.stat().st_size,
                "type": ftype,
                "updated": datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%H:%M:%S"),
            })
    return items


# ==================================================================
# AGENT TOOLS (Web Search, Write File, Run Python, Image, Voice)
# ==================================================================
async def tool_web_search(query: str) -> Dict[str, Any]:
    results = []
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            # 1. DuckDuckGo Instant Answer API
            r = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            if r.status_code == 200:
                d = r.json()
                if d.get("AbstractText"):
                    results.append({"title": d.get("Heading", query), "snippet": d["AbstractText"], "url": d.get("AbstractURL", "")})
                for t in (d.get("RelatedTopics") or [])[:4]:
                    if isinstance(t, dict) and t.get("Text"):
                        results.append({"title": t["Text"][:70], "snippet": t["Text"], "url": t.get("FirstURL", "")})

            # 2. Wikipedia search fallback (supports Uzbek & English!)
            if len(results) < 2:
                for wiki_lang in ("uz", "en"):
                    wr = await client.get(
                        f"https://{wiki_lang}.wikipedia.org/w/api.php",
                        params={"action": "opensearch", "search": query, "limit": 3, "format": "json"},
                        headers={"User-Agent": "ShohAIStudio/1.0"},
                    )
                    if wr.status_code == 200:
                        wd = wr.json()
                        for title, desc, link in zip(wd[1], wd[2], wd[3]):
                            results.append({"title": title, "snippet": desc or title, "url": link})
                    if results:
                        break
    except Exception as e:
        return {"tool": "web_search", "query": query, "ok": False, "summary": f"Qidiruv xatosi: {e}", "results": []}

    return {
        "tool": "web_search",
        "query": query,
        "ok": True,
        "summary": f"«{query}» bo'yicha {len(results)} ta natija topildi",
        "results": results[:5],
    }


def tool_write_file(filename: str, content: str) -> Dict[str, Any]:
    path = safe_ws_path(filename)
    path.write_text(content, encoding="utf-8")
    return {
        "tool": "write_file",
        "ok": True,
        "file": path.name,
        "summary": f"Fayl yaratildi: {path.name} ({len(content)} belgi)",
    }


def tool_run_python(code: str) -> Dict[str, Any]:
    # Lightweight safety guard against destructive shell commands
    blocked = ("rm -rf", "shutil.rmtree", "os.system", "subprocess.Popen", "format c:")
    if any(b in code.lower() for b in blocked):
        return {"tool": "run_python", "ok": False, "summary": "Xavfsizlik sababli bu kod bloklandi", "output": ""}
    script_path = WORKSPACE_DIR / "_last_run.py"
    script_path.write_text(code, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = (proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")
        out = out.strip()[:4000] or "(Kod muvaffaqiyatli bajarildi, chiqish bo'sh)"
        return {
            "tool": "run_python",
            "ok": proc.returncode == 0,
            "file": "_last_run.py",
            "summary": "Python kodi ishga tushirildi" if proc.returncode == 0 else "Python kodida xato chiqdi",
            "output": out,
        }
    except subprocess.TimeoutExpired:
        return {"tool": "run_python", "ok": False, "summary": "Kod 10 soniyadan oshib to'xtatildi", "output": "Timeout"}


async def tool_generate_image(prompt: str, filename: str = "") -> Dict[str, Any]:
    ts = datetime.datetime.now().strftime("%H%M%S")
    fname = safe_ws_path(filename or f"ai_image_{ts}.jpg").name
    if not fname.endswith((".jpg", ".jpeg", ".png", ".svg")):
        fname += ".jpg"
    out_path = WORKSPACE_DIR / fname

    # Try real free AI image generation via Pollinations API first
    try:
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&nologo=true"
        async with httpx.AsyncClient(timeout=28.0, follow_redirects=True) as client:
            r = await client.get(url)
            if r.status_code == 200 and len(r.content) > 5000 and "image" in r.headers.get("content-type", ""):
                out_path.write_bytes(r.content)
                return {
                    "tool": "generate_image",
                    "ok": True,
                    "file": out_path.name,
                    "summary": f"AI rasm yaratildi: {out_path.name}",
                }
    except Exception:
        pass

    # Clean futuristic SVG fallback if external image host is unreachable
    svg_name = Path(fname).stem + ".svg"
    svg_path = WORKSPACE_DIR / svg_name
    safe_title = prompt[:42].replace("<", "").replace(">", "").replace("&", "")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 800">
  <defs>
    <radialGradient id="bg" cx="50%" cy="45%" r="65%">
      <stop offset="0%" stop-color="#312e81"/>
      <stop offset="55%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#020617"/>
    </radialGradient>
    <linearGradient id="ring" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="50%" stop-color="#a855f7"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
  </defs>
  <rect width="800" height="800" fill="url(#bg)"/>
  <circle cx="400" cy="360" r="210" fill="none" stroke="url(#ring)" stroke-width="10" opacity="0.85"/>
  <circle cx="400" cy="360" r="145" fill="url(#ring)" opacity="0.22"/>
  <circle cx="400" cy="360" r="95" fill="url(#ring)" opacity="0.9"/>
  <text x="400" y="655" text-anchor="middle" fill="#e2e8f0" font-family="sans-serif" font-size="28" font-weight="bold">{safe_title}</text>
  <text x="400" y="698" text-anchor="middle" fill="#38bdf8" font-family="sans-serif" font-size="18">ShohAI Studio Vector Art</text>
</svg>"""
    svg_path.write_text(svg, encoding="utf-8")
    return {
        "tool": "generate_image",
        "ok": True,
        "file": svg_path.name,
        "summary": f"Vektor rasm yaratildi: {svg_path.name}",
    }


async def tool_speak_voice(text: str, voice_code: str = "uz-male") -> Dict[str, Any]:
    if not HAS_EDGE_TTS:
        return {"tool": "speak_voice", "ok": False, "summary": "edge-tts o'rnatilmagan"}
    ts = datetime.datetime.now().strftime("%H%M%S")
    out_path = WORKSPACE_DIR / f"voice_{ts}.mp3"
    voice = VOICES.get(voice_code, voice_code if "Neural" in voice_code else "uz-UZ-SardorNeural")
    try:
        comm = edge_tts.Communicate(text[:1200], voice=voice)
        await comm.save(str(out_path))
        return {
            "tool": "speak_voice",
            "ok": True,
            "file": out_path.name,
            "summary": f"Ovozli audio yaratildi ({voice}): {out_path.name}",
        }
    except Exception as e:
        return {"tool": "speak_voice", "ok": False, "summary": f"Ovoz yaratishda xato: {e}"}


# ==================================================================
# AI AGENT ORCHESTRATOR (Cloud LLM + Built-in Smart Fallback)
# ==================================================================
AGENT_SYSTEM_PROMPT = """You are ShohAI Agent — an elite autonomous AI assistant (similar to Arena.ai Agent Mode) capable of chatting, coding full websites, running Python, searching the web, generating AI images, and synthesizing neural voices.
Respond in the SAME language as the user (usually Uzbek, English, or Russian).

ALWAYS return a valid JSON object ONLY in this exact schema:
{
  "reply": "Clear, helpful response in Markdown",
  "tool_calls": [
    {"tool": "write_file", "filename": "index_demo.html", "content": "full html/code..."},
    {"tool": "run_python", "code": "print(2+2)"},
    {"tool": "web_search", "query": "search query"},
    {"tool": "generate_image", "prompt": "detailed English image prompt", "filename": "art.jpg"},
    {"tool": "speak_voice", "text": "text to read aloud", "voice": "uz-male"}
  ]
}

Rules:
- Use "tool_calls": [] when simply answering a question or chatting.
- When asked to create a website, game, app, or document, ALWAYS call "write_file" with complete, beautiful, self-contained HTML/CSS/JS (inline styles & scripts, zero external CDN dependencies!).
- Voices available for speak_voice: "uz-male", "uz-female", "en-male", "en-female", "ru-male".
- Keep JSON strictly valid!
"""


async def run_cloud_agent(user_msg: str, history: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    provider = cfg.get("provider", "none")
    key = (cfg.get("api_key") or "").strip()
    if not key or provider == "none":
        return None

    hist_txt = "\n".join(f"{m['role'].upper()}: {m['text'][:400]}" for m in history[-8:])
    ws_list = ", ".join(f["name"] for f in list_workspace_files()[:12]) or "(empty)"
    prompt = f"Workspace files: {ws_list}\n\nRecent conversation:\n{hist_txt}\n\nUSER: {user_msg}"

    try:
        async with httpx.AsyncClient(timeout=35.0) as client:
            if provider == "gemini":
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
                payload = {
                    "contents": [{"parts": [{"text": AGENT_SYSTEM_PROMPT + "\n\n" + prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.65},
                }
                r = await client.post(url, json=payload)
                r.raise_for_status()
                raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            elif provider == "groq":
                global ACTIVE_GROQ_MODEL
                url = "https://api.groq.com/openai/v1/chat/completions"
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                models_to_try = await get_groq_chat_models(client, key)
                last_err = None
                raw = None
                for model_id in models_to_try[:5]:
                    payload = {
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.6,
                        "max_tokens": 4096,
                    }
                    r = await client.post(url, headers=headers, json=payload)
                    if r.status_code == 400:
                        payload.pop("response_format", None)
                        r = await client.post(url, headers=headers, json=payload)
                    if r.status_code in (404, 403, 429):
                        last_err = r
                        continue
                    r.raise_for_status()
                    ACTIVE_GROQ_MODEL = model_id
                    raw = r.json()["choices"][0]["message"]["content"]
                    break
                if raw is None:
                    if last_err is not None:
                        last_err.raise_for_status()
                    return {"reply": "⚠️ Groq hisobingizda faol chat modeli topilmadi. API kalit ruxsatlarini tekshiring.", "tool_calls": []}
            else:
                return None

            try:
                parsed = json.loads(raw)
            except Exception:
                m = re.search(r"\{[\s\S]*\}", raw)
                if m:
                    parsed = json.loads(m.group(0))
                else:
                    # Extract HTML fence if present
                    hm = re.search(r"```html\s*([\s\S]*?)```", raw, re.I)
                    if hm:
                        return {
                            "reply": re.sub(r"```html[\s\S]*?```", "", raw, flags=re.I).strip() or "Sayt tayyorlandi!",
                            "tool_calls": [{"tool": "write_file", "filename": "index_ai.html", "content": hm.group(1).strip()}],
                        }
                    return {"reply": raw, "tool_calls": []}

            if isinstance(parsed, dict) and "reply" in parsed:
                return parsed
    except httpx.HTTPStatusError as e:
        detail = e.response.text[:180] if e.response is not None else str(e)
        return {"reply": f"⚠️ AI API xatosi (HTTP {e.response.status_code}): `{detail}`\n\nSozlamalardagi API kalitni tekshiring!", "tool_calls": []}
    except Exception as e:
        return {"reply": f"⚠️ AI API ulanishida xatolik yuz berdi (`{type(e).__name__}`). Sozlamalardagi API kalitni tekshiring!", "tool_calls": []}
    return None


def build_demo_landing_html(topic: str) -> str:
    title = topic.strip()[:40] or "Kosmik Kelajak"
    return f"""<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:system-ui,sans-serif;background:radial-gradient(circle at 20% 15%,#312e81,#09071a 60%);color:#fff;min-height:100vh;padding:32px 20px;display:flex;align-items:center;justify-content:center}}
  .card{{max-width:680px;width:100%;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.16);border-radius:28px;padding:38px 30px;backdrop-filter:blur(16px);text-align:center;box-shadow:0 24px 60px rgba(0,0,0,.55)}}
  .badge{{display:inline-block;padding:6px 14px;border-radius:999px;background:linear-gradient(135deg,#38bdf8,#a855f7);font-size:12px;font-weight:900;letter-spacing:1px;margin-bottom:16px}}
  h1{{font-size:38px;line-height:1.15;margin-bottom:14px;background:linear-gradient(90deg,#fff,#7dd3fc,#fde047);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
  p{{color:#cbd5e1;font-size:16px;line-height:1.6;margin-bottom:26px}}
  .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:26px}}
  .box{{background:rgba(0,0,0,.28);border:1px solid rgba(255,255,255,.1);border-radius:16px;padding:16px 10px}}
  .box b{{display:block;font-size:22px;color:#fde047;margin-bottom:4px}}
  .box span{{font-size:12px;color:#94a3b8}}
  button{{background:linear-gradient(135deg,#fbbf24,#f43f5e);color:#fff;border:none;padding:14px 28px;border-radius:14px;font-size:16px;font-weight:900;cursor:pointer;box-shadow:0 10px 25px rgba(244,63,94,.4)}}
  button:active{{transform:scale(.96)}}
</style>
</head>
<body>
  <div class="card">
    <span class="badge">✨ SHOH AI AGENT YARATDI</span>
    <h1>{title}</h1>
    <p>Ushbu zamonaviy interaktiv web-sahifa ShohAI Agent Studio tomonidan avtomatik generatsiya qilindi va o'ng tomonda jonli ko'rsatilmoqda!</p>
    <div class="grid">
      <div class="box"><b>100%</b><span>Tezkor Dizayn</span></div>
      <div class="box"><b>AI PRO</b><span>Avto Generatsiya</span></div>
      <div class="box"><b id="cnt">0</b><span>Bosishlar</span></div>
    </div>
    <button onclick="document.getElementById('cnt').textContent = +document.getElementById('cnt').textContent + 1">🚀 Sinab ko'rish</button>
  </div>
</body>
</html>"""


async def run_builtin_agent(msg: str) -> Dict[str, Any]:
    """Built-in tool-capable agent so the website works impressively even with ZERO API key!"""
    t = msg.lower()
    calls = []

    if any(k in t for k in ["sayt", "website", "sahifa", "html", "o'yin yasa", "landing"]):
        topic = re.sub(r"(menga|yasa|yarat|sayt|website|sahifa|html|ber|qilib)", "", msg, flags=re.I).strip() or "ShohAI Kelajak Sayti"
        calls.append({"tool": "write_file", "filename": "yangi_sayt.html", "content": build_demo_landing_html(topic)})
        return {
            "reply": f"🚀 **«{topic}»** mavzusida zamonaviy interaktiv web-sayt yaratdim!\n\nO'ng tomondagi **Live Preview** oynasida saytingizni hoziroq bosib sinab ko'rishingiz va yuklab olishingiz mumkin.",
            "tool_calls": calls,
        }

    if any(k in t for k in ["rasm", "chiz", "image", "draw", "logo", "surat"]):
        prompt = re.sub(r"(menga|rasm|chiz|yarat|ber|image|draw)", "", msg, flags=re.I).strip() or "futuristic glowing cosmic city in space, 8k digital art"
        calls.append({"tool": "generate_image", "prompt": prompt})
        return {
            "reply": f"🎨 **«{prompt}»** bo'yicha AI rasm yaratildi va o'ng tomondagi ko'rish oynasida ochildi!",
            "tool_calls": calls,
        }

    if any(k in t for k in ["ovoz", "o'qib ber", "oqib ber", "speak", "audio", "gapirib ber"]):
        say = re.sub(r"(menga|ovoz|yarat|o['’]?qib ber|gapirib ber|speak|audio|qilib ber)[:\s]*", "", msg, flags=re.I).strip() or "Salom! Men ShohAI Agent Studiyaman. Sizning shaxsiy sun'iy intellekt web saytingiz tayyor!"
        v = "en-female" if re.search(r"[a-z]{5,}", say) and not any(w in say.lower() for w in ["salom", "men", "siz", "uchun", "bilan"]) else "uz-male"
        calls.append({"tool": "speak_voice", "text": say, "voice": v})
        return {
            "reply": f"🎙 Matningiz professional neural ovozda audio faylga aylantirildi! O'ng tomonda **▶ Play** bosib eshiting.",
            "tool_calls": calls,
        }

    if any(k in t for k in ["python", "kod", "hisobla", "fibonach", "calculate", "run"]):
        code = (
            "# ShohAI Python Sandbox Demo\n"
            "import datetime, math\n"
            "print('Vaqt:', datetime.datetime.now().strftime('%H:%M:%S'))\n"
            "fib = [0, 1]\n"
            "for _ in range(10): fib.append(fib[-1] + fib[-2])\n"
            "print('Fibonachchi sonlari:', fib)\n"
            "print('Pi * 100 =', round(math.pi * 100, 4))\n"
        )
        calls.append({"tool": "run_python", "code": code})
        return {
            "reply": "🐍 Python kodini yozib, jonli sandbox ichida ishga tushirdim! Natijasini pastdagi vosita kartochkasida ko'ring.",
            "tool_calls": calls,
        }

    if any(k in t for k in ["qidir", "search", "nima bu", "kim bu", "haqida", "fakt"]):
        q = re.sub(r"(internetdan|qidir|topib ber|search|haqida|ma'lumot|malumot|ber)", "", msg, flags=re.I).strip() or msg
        calls.append({"tool": "web_search", "query": q})
        return {
            "reply": f"🌐 **«{q}»** bo'yicha internetdan ma'lumot qidirdim! Natijalar vosita kartochkasida chiqdi.\n\n💡 *To'liq ChatGPT/Gemini kabi erkin javoblar va cheksiz kodlash uchun yuqoridagi **⚙ Sozlamalar** tugmasiga bepul **Google Gemini** yoki **Groq** API kalitini qo'ying!*",
            "tool_calls": calls,
        }

    return {
        "reply": (
            "👋 **Salom! Men ShohAI Agent Studio** — sizning xuddi Arena.ai kabi o'z AI Agent web saytingizman!\n\n"
            "Hoziroq sinab ko'ring:\n"
            "- 🌐 **«Kosmik do'kon saytini yasa»** — tayyor HTML sayt yozib o'ngda jonli ochaman\n"
            "- 🎨 **«Cyberpunk robot rasmini chiz»** — AI rasm yarataman\n"
            "- 🎙 **«Ovoz yarat: Salom, men ShohAI man»** — neural ovozli MP3 yarataman\n"
            "- 🐍 **«Python kod yozib ishlat»** — jonli kod ishga tushiraman\n"
            "- 🔍 **«Yupiter haqida internetdan qidir»** — jonli qidiruv qilaman\n\n"
            "⚡ **100% Super-Aql yoqish uchun:** o'ng tepadan **⚙ Sozlamalar** → bepul **Gemini** (`aistudio.google.com`) yoki **Groq** (`console.groq.com`) kalitini kiriting!"
        ),
        "tool_calls": [],
    }


async def execute_tool_calls(tool_calls: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Optional[str]]:
    results = []
    preview_file = None
    for tc in tool_calls[:5]:
        tname = tc.get("tool")
        if tname == "write_file":
            res = tool_write_file(tc.get("filename", "app.html"), tc.get("content", ""))
        elif tname == "run_python":
            res = tool_run_python(tc.get("code", ""))
        elif tname == "web_search":
            res = await tool_web_search(tc.get("query", ""))
        elif tname == "generate_image":
            res = await tool_generate_image(tc.get("prompt", "abstract cosmic art"), tc.get("filename", ""))
        elif tname == "speak_voice":
            res = await tool_speak_voice(tc.get("text", ""), tc.get("voice", "uz-male"))
        else:
            continue
        results.append(res)
        if res.get("file"):
            preview_file = res["file"]
    return results, preview_file


# ==================================================================
# FASTAPI APP & ENDPOINTS
# ==================================================================
app = FastAPI(title="ShohAI Agent Studio")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatReq(BaseModel):
    session_id: str = "default"
    message: str


class CfgReq(BaseModel):
    site_name: Optional[str] = None
    provider: Optional[str] = None
    api_key: Optional[str] = None


@app.get("/")
async def index():
    return FileResponse(str(BASE_DIR / "index.html"))


@app.get("/api/info")
async def api_info():
    cfg = load_config()
    return {
        "site_name": cfg.get("site_name", "ShohAI Studio"),
        "provider": cfg.get("provider", "none"),
        "has_api_key": bool(cfg.get("api_key")),
        "files": list_workspace_files(),
    }


@app.post("/api/config")
async def api_set_config(req: CfgReq):
    cfg = load_config()
    data = req.model_dump(exclude_none=True)
    if data.get("api_key") == "":
        data.pop("api_key", None)
    else:
        GROQ_MODELS_CACHE.clear()
    cfg.update(data)
    save_config(cfg)
    return {"ok": True, "site_name": cfg["site_name"], "provider": cfg["provider"], "has_api_key": bool(cfg.get("api_key"))}


@app.post("/api/chat")
async def api_chat(req: ChatReq):
    msg = req.message.strip()
    if not msg:
        raise HTTPException(400, "Bo'sh xabar")

    cfg = load_config()
    hist = SESSIONS.setdefault(req.session_id, [])
    hist.append({"role": "user", "text": msg})

    plan = await run_cloud_agent(msg, hist, cfg)
    if plan is None:
        plan = await run_builtin_agent(msg)

    tool_results, preview_file = await execute_tool_calls(plan.get("tool_calls") or [])
    reply = plan.get("reply", "Bajarildi!")
    hist.append({"role": "assistant", "text": reply})
    if len(hist) > 30:
        del hist[:-20]

    return {
        "reply": reply,
        "tools": tool_results,
        "preview_file": preview_file,
        "files": list_workspace_files(),
    }


@app.get("/api/files")
async def api_files():
    return {"files": list_workspace_files()}


@app.get("/api/files/{filename}")
async def api_get_file(filename: str):
    path = safe_ws_path(filename)
    if not path.exists():
        raise HTTPException(404, "Fayl topilmadi")
    return FileResponse(str(path))


@app.get("/api/files/{filename}/text")
async def api_get_file_text(filename: str):
    path = safe_ws_path(filename)
    if not path.exists():
        raise HTTPException(404, "Fayl topilmadi")
    return {"name": path.name, "content": path.read_text(encoding="utf-8", errors="replace")}


@app.delete("/api/files/{filename}")
async def api_del_file(filename: str):
    path = safe_ws_path(filename)
    if path.exists():
        path.unlink()
    return {"ok": True, "files": list_workspace_files()}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
