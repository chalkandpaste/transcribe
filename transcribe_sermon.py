#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx_whisper


def timestamp_mmss(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds - (minutes * 60)
    return f"{minutes:02d}:{secs:06.3f}"


def clean_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return text.strip()


def looks_like_sentence_end(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?"))


def is_tiny_fragment(text: str, max_words: int = 3) -> bool:
    words = re.findall(r"\b\w+\b", text)
    return len(words) <= max_words


def merge_micro_segments(
    segments: List[Dict[str, Any]],
    *,
    max_gap: float = 0.45,
    tiny_word_threshold: int = 3,
    min_combined_chars: int = 40,
) -> List[Dict[str, Any]]:
    """
    Merge Whisper's tiny fragments into larger, more human-readable segments.
    Conservative first pass: merges short adjacent fragments separated by small gaps.
    """
    if not segments:
        return []

    merged: List[Dict[str, Any]] = []
    current = dict(segments[0])

    for seg in segments[1:]:
        current_text = clean_spacing(str(current.get("text", "")))
        seg_text = clean_spacing(str(seg.get("text", "")))

        current_end = float(current.get("end", 0.0))
        seg_start = float(seg.get("start", 0.0))
        gap = max(0.0, seg_start - current_end)

        should_merge = False

        if gap <= max_gap:
            if is_tiny_fragment(current_text, tiny_word_threshold):
                should_merge = True
            elif is_tiny_fragment(seg_text, tiny_word_threshold):
                should_merge = True
            elif len(current_text) < min_combined_chars:
                should_merge = True
            elif not looks_like_sentence_end(current_text):
                should_merge = True

        if should_merge:
            current["end"] = seg.get("end", current.get("end"))
            current["text"] = clean_spacing(f"{current_text} {seg_text}")
        else:
            current["text"] = current_text
            merged.append(current)
            current = dict(seg)

    current["text"] = clean_spacing(str(current.get("text", "")))
    merged.append(current)
    return merged


def paragraphize(
    segments: List[Dict[str, Any]],
    *,
    paragraph_gap: float = 1.5,
    target_chars: int = 700,
    max_chars: int = 1100,
) -> List[Dict[str, Any]]:
    """
    Group merged segments into paragraphs.
    Starts a new paragraph on:
      - larger pause
      - sentence-ending text once paragraph is reasonably long
      - hard max character limit
    """
    if not segments:
        return []

    paragraphs: List[Dict[str, Any]] = []

    current_texts: List[str] = []
    para_start = float(segments[0]["start"])
    para_end = float(segments[0]["end"])
    prev_end = para_start

    for i, seg in enumerate(segments):
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])
        seg_text = clean_spacing(str(seg["text"]))

        gap = max(0.0, seg_start - prev_end)
        current_preview = clean_spacing(" ".join(current_texts))
        current_len = len(current_preview)

        should_break_before = False
        if current_texts:
            if gap >= paragraph_gap:
                should_break_before = True
            elif current_len >= max_chars:
                should_break_before = True

        if should_break_before:
            paragraph_text = clean_spacing(" ".join(current_texts))
            paragraphs.append(
                {
                    "start": para_start,
                    "end": para_end,
                    "text": paragraph_text,
                }
            )
            current_texts = []
            para_start = seg_start

        current_texts.append(seg_text)
        para_end = seg_end
        prev_end = seg_end

        # Optional break after this segment if the paragraph is "long enough" and ends cleanly.
        current_joined = clean_spacing(" ".join(current_texts))
        if (
            i < len(segments) - 1
            and len(current_joined) >= target_chars
            and looks_like_sentence_end(seg_text)
        ):
            paragraphs.append(
                {
                    "start": para_start,
                    "end": para_end,
                    "text": current_joined,
                }
            )
            current_texts = []
            next_seg = segments[i + 1]
            para_start = float(next_seg["start"])

    if current_texts:
        paragraphs.append(
            {
                "start": para_start,
                "end": para_end,
                "text": clean_spacing(" ".join(current_texts)),
            }
        )

    return paragraphs


def write_plaintext(paragraphs: List[Dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for para in paragraphs:
            f.write(para["text"].strip())
            f.write("\n\n")


def write_timestamped(paragraphs: List[Dict[str, Any]], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for para in paragraphs:
            start = timestamp_mmss(float(para["start"]))
            end = timestamp_mmss(float(para["end"]))
            f.write(f"[{start} --> {end}] {para['text'].strip()}\n\n")


def write_debug_json(
    *,
    raw_result: Dict[str, Any],
    merged_segments: List[Dict[str, Any]],
    paragraphs: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    payload = {
        "full_text": raw_result.get("text", ""),
        "language": raw_result.get("language"),
        "raw_segments": raw_result.get("segments", []),
        "merged_segments": merged_segments,
        "paragraphs": paragraphs,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def transcribe_file(
    input_file: Path,
    *,
    model: str,
    word_timestamps: bool,
    temperature: float,
    output_dir: Optional[Path],
) -> Dict[str, Path]:
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    out_dir = output_dir if output_dir else input_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = input_file.stem
    txt_out = out_dir / f"{stem}.txt"
    ts_out = out_dir / f"{stem}.timestamped.txt"
    json_out = out_dir / f"{stem}.debug.json"

    print(f"Transcribing: {input_file}")
    print(f"Model: {model}")

    result = mlx_whisper.transcribe(
        str(input_file),
        path_or_hf_repo=model,
        word_timestamps=word_timestamps,
        temperature=temperature,
    )

    raw_segments = result.get("segments", [])
    if not raw_segments:
        # Fallback in case a model or API variant returns only text.
        full_text = clean_spacing(str(result.get("text", "")))
        paragraphs = [{"start": 0.0, "end": 0.0, "text": full_text}] if full_text else []
        merged_segments = paragraphs
    else:
        normalized_segments = []
        for seg in raw_segments:
            normalized_segments.append(
                {
                    "start": float(seg.get("start", 0.0)),
                    "end": float(seg.get("end", 0.0)),
                    "text": clean_spacing(str(seg.get("text", ""))),
                }
            )

        merged_segments = merge_micro_segments(normalized_segments)
        paragraphs = paragraphize(merged_segments)

    write_plaintext(paragraphs, txt_out)
    write_timestamped(paragraphs, ts_out)
    write_debug_json(
        raw_result=result,
        merged_segments=merged_segments,
        paragraphs=paragraphs,
        output_path=json_out,
    )

    return {
        "txt": txt_out,
        "timestamped": ts_out,
        "debug_json": json_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local sermon transcription for Apple Silicon using mlx-whisper."
    )
    parser.add_argument("input", help="Path to an audio file (e.g. MP3, M4A, WAV)")
    parser.add_argument(
        "--model",
        default="mlx-community/whisper-large-v3-turbo",
        help="MLX Whisper model repo or local path",
    )
    parser.add_argument(
        "--no-word-timestamps",
        action="store_true",
        help="Disable word timestamps in mlx-whisper",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Decoding temperature",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory",
    )

    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    outputs = transcribe_file(
        input_path,
        model=args.model,
        word_timestamps=not args.no_word_timestamps,
        temperature=args.temperature,
        output_dir=output_dir,
    )

    print("\nWrote:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
