import os
import torch
import whisper
from pyannote.audio import Pipeline
import warnings

#  Aquí pegas tu token directamente
hf_token = ""

# Evita symlinks en Windows
os.environ["SPEECHBRAIN_LOCAL_BACKEND"] = "copy"
warnings.filterwarnings("ignore")

audio_path = "C:/Users/Usuario/Documents/SoundText/audio.mp3"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Cargar modelos
model = whisper.load_model("small", device=device)
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization", use_auth_token=hf_token)

# Procesar audio
diarization = pipeline(audio_path)
result = model.transcribe(audio_path)

lines = []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    start, end = turn.start, turn.end
    segment_text = ""
    for seg in result["segments"]:
        if isinstance(seg, dict) and seg.get("start") is not None and seg.get("end") is not None:
            if seg["start"] >= start and seg["end"] <= end:
                segment_text += seg.get("text", "") + " "
    if segment_text.strip():
        lines.append(f"[{start:.2f} - {end:.2f}] {speaker}: {segment_text.strip()}")

with open("transcripcion.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Transcripción completa guardada en transcripcion.txt")
