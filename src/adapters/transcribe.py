"""argv: media, language or "", model repo, output json, "verbatim" | "clean" | clips json.

Clips json is a list of clips, each a list of [start, end] seconds joined together; the output is
then a list with the text of each clip.
"""

import json
import sys

import mlx_whisper
import numpy as np
from mlx_whisper.audio import SAMPLE_RATE, load_audio

media, language, model, out, mode = sys.argv[1:6]
audio = load_audio(media)
if mode.startswith("["):
    texts = []
    for clip in json.loads(mode):
        parts = [audio[int(max(a, 0) * SAMPLE_RATE) : int(b * SAMPLE_RATE)] for a, b in clip]
        heard = mlx_whisper.transcribe(
            np.concatenate(parts),
            path_or_hf_repo=model,
            language=language.split("-")[0].lower() or None,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        texts.append(heard["text"])
    with open(out, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    sys.exit()

options = {}
if mode == "verbatim":
    # Whisper hides hesitations unless primed with some. The primer must match the spoken
    # language, or it drags the transcript towards English.
    primers = {
        "en": "Um, uh, uhm, erm, ah, eh, hmm, like, you know, so, yeah... what what, with with...",
        "pt": "Hum, ãh, éé, ahn, tipo, né, então, assim... o que o que, com com...",
    }
    if not language:
        language = mlx_whisper.transcribe(audio[: 45 * SAMPLE_RATE], path_or_hf_repo=model)["language"]
    options = {
        "suppress_tokens": [],
        "temperature": 0.0,
        "initial_prompt": primers.get(language.split("-")[0].lower()),
    }
result = mlx_whisper.transcribe(
    audio,
    path_or_hf_repo=model,
    language=language.split("-")[0].lower() or None,
    word_timestamps=True,
    # Carrying text across windows makes Whisper loop on long recordings.
    condition_on_previous_text=False,
    **options,
)
with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2, default=float)
