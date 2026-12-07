"""Vercel Python serverless entrypoint (WSGI). All /api/* routes are rewritten here by vercel.json."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentrag.web import app  # noqa: E402  (Vercel looks for a module-level `app`)
