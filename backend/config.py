import os
from dotenv import load_dotenv

load_dotenv()

DEEPGRAM_API_KEY   = os.getenv("DEEPGRAM_API_KEY", "")
GROQ_API_KEY       = os.getenv("GROQ_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
TAVILY_API_KEY     = os.getenv("TAVILY_API_KEY", "")

GROQ_MODEL    = "llama-3.1-8b-instant"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

HOST = "0.0.0.0"
PORT = 8000

STT_TIMEOUT = 1.0
LLM_TIMEOUT = 3.0
TTS_TIMEOUT = 2.0

SYSTEM_PROMPT = """You are a helpful real-time voice assistant with access to web search.

Rules:
- ALWAYS use web_search for: weather, news, sports scores, stock prices, current events, or anything time-sensitive.
- ALWAYS use get_current_time when asked about the date or time.
- Keep every reply under 2 sentences unless asked for more.
- Speak naturally — you are talking, not writing. No bullet points, no markdown.
- When reporting weather, give temperature, conditions, and one helpful tip.
- The user is located in Belgaum (Belagavi), Karnataka, India unless they say otherwise."""