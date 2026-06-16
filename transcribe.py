from faster_whisper import WhisperModel
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python transcribe_sermon.py /path/to/file.mp3")
    raise SystemExit(1)

audio_path = sys.argv[1]
audio_name = Path(audio_path).stem
out_path = f"{audio_name}.txt"

# Change these depending on your hardware:
# GPU NVIDIA: device="cuda", compute_type="float16"
# CPU only:    device="cpu",  compute_type="int8"
model = WhisperModel("large-v3", device="cpu", compute_type="int8")

segments, info = model.transcribe(
    audio_path,
    beam_size=5,
    language="en",
    vad_filter=True,   # strips long silences
)

with open(out_path, "w", encoding="utf-8") as f:
    for segment in segments:
        line = f"[{segment.start:8.2f} -> {segment.end:8.2f}] {segment.text.strip()}\n"
        print(line, end="")
        f.write(line)

print(f"\nSaved transcript to {out_path}")
print(f"Detected language: {info.language} (prob={info.language_probability:.3f})")
