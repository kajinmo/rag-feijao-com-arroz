import os
#import numpy as np
from dotenv import load_dotenv
from google import genai
#from google.genai import types

load_dotenv()

client = genai.Client()

for m in client.models.list():
    actions = getattr(m, "supported_actions", []) or []
    if "generateContent" in actions or "embedContent" in actions:
        print(f"{m.name} -> {actions}")