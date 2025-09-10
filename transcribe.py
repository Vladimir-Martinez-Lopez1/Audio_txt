import whisper
const API_URL = import.meta.env.VITE_API_URL //variable de entorno para la url de la api

#separa el texto en fragmentos de 260 palabras
def split_text_every_n_words(text, n=26):
    words = text.split()
    chunks = []
    for i in range(0, len(words), n):
        chunk = " ".join(words[i:i+n])
        chunks.append(chunk)
    return "\n\n".join(chunks)

model = whisper.load_model("small")
audio_path = "C:/Users/Usuario/Documents/SoundText/videoplayback.m4a"
result = model.transcribe(audio_path)

# Formatear con saltos cada 260 palabras
formatted_text = split_text_every_n_words(result["text"], 26)

# Guardar en archivo
with open("transcripcion.txt", "w", encoding="utf-8") as f:
    f.write(formatted_text)



