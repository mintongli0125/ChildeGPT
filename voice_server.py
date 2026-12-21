"""
voice_server.py  -  your own voice, as a tiny local API for the Childe page.

Zero-shot cloning: there is NO training. It copies your voice from a short sample.

1) Record 10-30 seconds of YOU doing Childe: playful, smug, a bit cocky, then a calm serious line.
   Clean room, one speaker, no music. Save as voice.mp3 (or .wav) next to this file.
   The clone picks up your timbre AND some of the delivery, so perform the sample the way you want him to sound.

2) Install (Python 3.11 recommended):
       pip install chatterbox-tts fastapi uvicorn scipy
   (First run downloads the model, about 1-2 GB.)

3) Run:
       uvicorn voice_server:app --port 8008
   Then put http://localhost:8008 in the page's settings under "Cloned voice server URL".

Options (environment variables):
   VOICE_SAMPLE=voice.mp3     path to your recording
   CB_MODEL=turbo|original    turbo is lighter and fine on CPU; original is bigger (GPU recommended)
                              and is the one that reacts to the emotion tag from the page
"""
import io
import os

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from scipy.io import wavfile

REF = os.environ.get("VOICE_SAMPLE", "voice.mp3")
MODEL = os.environ.get("CB_MODEL", "turbo")
device = "cuda" if torch.cuda.is_available() else "cpu"

if MODEL == "original":
    from chatterbox.tts import ChatterboxTTS as TTS
else:
    from chatterbox.tts_turbo import ChatterboxTurboTTS as TTS

print(f"Loading Chatterbox ({MODEL}) on {device}...")
model = TTS.from_pretrained(device=device)
print("Ready. Voice sample:", REF)

# how dramatic each mood should sound (only used by CB_MODEL=original)
EXAGGERATION = {
    "playful": 0.7, "happy": 0.7, "smug": 0.65, "serious": 0.35,
    "angry": 0.8, "surprised": 0.8, "sad": 0.4, "neutral": 0.5,
}


class Req(BaseModel):
    text: str
    emotion: str = "neutral"


app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def allow_private_network(request, call_next):
    resp = await call_next(request)
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "device": device}


@app.post("/tts")
def tts(r: Req):
    kw = {"audio_prompt_path": REF}
    if MODEL == "original":
        kw["exaggeration"] = EXAGGERATION.get(r.emotion, 0.5)
        kw["cfg_weight"] = 0.4
    with torch.inference_mode():
        wav = model.generate(r.text, **kw)
    buf = io.BytesIO()
    wavfile.write(buf, model.sr, wav.squeeze().cpu().numpy())
    return Response(buf.getvalue(), media_type="audio/wav")
