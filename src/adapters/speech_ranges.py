"""argv: 16-bit PCM wav (16 kHz mono), output json. Writes [[start, end], ...] where someone speaks."""

import json
import sys
import wave

from pysilero_vad import SileroVoiceActivityDetector

GAP = 0.4  # seconds of quiet that still belong to the same stretch of speech

with wave.open(sys.argv[1]) as f:
    pcm = f.readframes(f.getnframes())
vad = SileroVoiceActivityDetector()
size = vad.chunk_bytes()
ranges = []
for i in range(0, len(pcm) - size + 1, size):
    if vad(pcm[i : i + size]) < 0.5:
        continue
    start, end = i / 32000, (i + size) / 32000
    if ranges and start - ranges[-1][1] <= GAP:
        ranges[-1][1] = end
    else:
        ranges.append([start, end])
with open(sys.argv[2], "w") as f:
    json.dump(ranges, f)
