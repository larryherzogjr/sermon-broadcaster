"""Plain-text exports of a selection on the review editor’s working timeline."""
import re

# Caption timecodes occasionally occur inside the text as well as in metadata.
_CAPTION_TIME = re.compile(r"\[(?:\d+:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?\]")


def readable_text(passages):
    paragraphs = []
    words = []
    previous_end = None
    for start, end, text in passages:
        clean = _CAPTION_TIME.sub(" ", text).split()
        if not clean:
            continue
        if words and previous_end is not None and start is not None and start - previous_end >= 2:
            paragraphs.append(" ".join(words))
            words = []
        for word in clean:
            words.append(word)
            if len(words) >= 70 and word.rstrip('”"’\')]').endswith((".", "!", "?")):
                paragraphs.append(" ".join(words))
                words = []
        previous_end = end
    if words:
        paragraphs.append(" ".join(words))
    return "\n\n".join(paragraphs).strip()


def selected_text(transcript, start, end):
    """Use punctuated segments, clipping only the edge segments to timed words."""
    passages = []
    for segment in transcript.get("segments", []):
        left, right = segment["start"], segment["end"]
        if right <= start or left >= end:
            continue
        text = segment["text"]
        if left < start or right > end:
            edge_words = [
                w for w in transcript.get("words", [])
                if left <= (w["start"] + w["end"]) / 2 < right
            ]
            if not edge_words:
                return ""  # No reliable way to split this segment without its audio.
            text = " ".join(w["word"] for w in edge_words
                            if start <= (w["start"] + w["end"]) / 2 < end)
        passages.append((left, right, text))
    return readable_text(passages)


def transcribed_text(transcript):
    segments = transcript.get("segments") or []
    text = readable_text((s["start"], s["end"], s["text"]) for s in segments)
    return text or readable_text([(None, None, transcript.get("full_text") or "")])
