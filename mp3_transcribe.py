import argparse
import contextlib
import io
import json
import os
import re
import requests
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def default_model_name() -> str:
    cache_root = Path(os.environ.get("MODELSCOPE_CACHE") or (Path.home() / ".cache" / "modelscope"))
    local_model = cache_root / "hub" / "models" / "iic" / "SenseVoiceSmall"
    if local_model.exists():
        return str(local_model)
    return "iic/SenseVoiceSmall"


MODEL_NAME = default_model_name()
CCD_WHISPER_BASE = "base"


def hidden_subprocess_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def clean_sensevoice_text(value) -> str:
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        value = "".join(parts)
    elif isinstance(value, dict):
        value = str(value.get("text", ""))
    text = re.sub(r"<\|[^>]+?\|>", "", str(value or ""))
    return normalize_text(text)


def strip_ivr_prompt(text: str) -> str:
    text = str(text or "")
    patterns = [
        r"请输入四位数字分机号[，,。]?与井号键结束[，,。]?",
        r"请输入四位数字分机号.*?结束[，,。]?",
        r"四位数字分机号是京东隐私号为您服务[，,。]?",
        r"四位数字分机号是[，,。]?",
        r"京东隐私号为您服务[，,。]?",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text)
    return normalize_text(text)


def has_meaningful_text(text: str) -> bool:
    return bool(re.search(r"[0-9A-Za-z\u4e00-\u9fff]", str(text or "")))


def fmt_ts(seconds) -> str:
    try:
        seconds = max(0, float(seconds))
    except Exception:
        seconds = 0
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def find_ffmpeg(explicit: Optional[str] = None) -> str:
    candidates = [
        explicit,
        shutil.which("ffmpeg"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).exists():
            return str(candidate)
    except Exception:
        pass
    raise FileNotFoundError("ffmpeg not found")


def find_ffprobe(ffmpeg_path: str) -> str:
    ffmpeg = Path(ffmpeg_path)
    candidate = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("ffprobe")
    if found:
        return found
    fallback = r"C:\ffmpeg\bin\ffprobe.exe"
    if Path(fallback).exists():
        return fallback
    raise FileNotFoundError("ffprobe not found")


def audio_duration(audio_path: Path, ffprobe_path: str) -> float:
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    output = subprocess.check_output(cmd, text=True, errors="replace").strip()
    return float(output or 0)


def load_model(model_name: str):
    from funasr import AutoModel

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return AutoModel(
            model=model_name,
            trust_remote_code=True,
            disable_update=True,
        )


def load_whisper_model(model_path: str):
    import whisper

    if Path(model_path).exists():
        return whisper.load_model(model_path)
    return whisper.load_model("base")


def transcribe_file_whisper(audio_path: Path, model) -> dict:
    result = model.transcribe(str(audio_path), fp16=False, language="zh")
    text = normalize_text(result.get("text", ""))
    return {
        "call_id": audio_path.stem,
        "audio_file": str(audio_path),
        "asr_model": "whisper-base",
        "text": text,
        "raw_result": {
            "language": result.get("language"),
            "segments": result.get("segments", []),
        },
    }


def transcribe_wav(wav_path: Path, model) -> str:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result = model.generate(
            input=str(wav_path),
            language="zh",
            use_itn=True,
            batch_size_s=60,
        )
    return clean_sensevoice_text(result)


def transcribe_wav_aliyun(wav_path: Path, config: dict) -> str:
    api_key = config.get("api_key") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIYUN_DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing Aliyun DashScope API key. Set aliyun.api_key in config or DASHSCOPE_API_KEY.")
    endpoint = config.get("endpoint") or "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"
    model = config.get("model") or "paraformer-v2"
    raise RuntimeError(
        "Aliyun Bailian recorded-speech ASR requires a public HTTP/HTTPS or oss:// file URL. "
        "Local direct upload is not supported by the official Paraformer REST API yet. "
        "Please configure OSS upload before enabling aliyun engine."
    )


def transcribe_file(
    audio_path: Path,
    transcriber,
    ffmpeg_path: str,
    chunk_seconds: int = 30,
    asr_model: str = MODEL_NAME,
) -> dict:
    ffprobe_path = find_ffprobe(ffmpeg_path)
    duration = audio_duration(audio_path, ffprobe_path)
    segments = []
    with tempfile.TemporaryDirectory() as temp_dir:
        starts = [0.0] if duration <= chunk_seconds else [float(i) for i in range(0, int(duration) + 1, chunk_seconds)]
        for index, start in enumerate(starts):
            if start >= duration:
                continue
            end = min(duration, start + chunk_seconds)
            wav_path = Path(temp_dir) / f"chunk_{index:04d}.wav"
            cmd = [
                ffmpeg_path,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{end - start:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(wav_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **hidden_subprocess_kwargs())
            text = transcriber(wav_path)
            segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    text = normalize_text("".join(segment["text"] for segment in segments))
    return {
        "call_id": audio_path.stem,
        "audio_file": str(audio_path),
        "asr_model": asr_model,
        "duration": duration,
        "text": text,
        "segments": segments,
    }


def extract_channel(audio_path: Path, output_path: Path, ffmpeg_path: str, channel_index: int) -> None:
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(audio_path),
        "-af",
        f"pan=mono|c0=c{channel_index}",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **hidden_subprocess_kwargs())


def detect_speech_intervals(
    wav_path: Path,
    ffmpeg_path: str,
    duration: float,
    silence_noise: str = "-35dB",
    min_silence: float = 0.45,
    min_speech: float = 0.35,
) -> list[tuple[float, float]]:
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-nostats",
        "-i",
        str(wav_path),
        "-af",
        f"silencedetect=noise={silence_noise}:d={min_silence}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        **hidden_subprocess_kwargs(),
    )
    silence_events = []
    for line in proc.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*([0-9.]+)", line)
        if start_match:
            silence_events.append(("start", float(start_match.group(1))))
            continue
        end_match = re.search(r"silence_end:\s*([0-9.]+)", line)
        if end_match:
            silence_events.append(("end", float(end_match.group(1))))

    intervals = []
    cursor = 0.0
    silence_start = None
    for kind, seconds in silence_events:
        if kind == "start":
            silence_start = seconds
            if silence_start - cursor >= min_speech:
                intervals.append((cursor, silence_start))
        elif kind == "end":
            cursor = seconds
            silence_start = None
    if duration - cursor >= min_speech:
        intervals.append((cursor, duration))

    if not intervals and duration > 0:
        return [(0.0, duration)]
    return merge_short_intervals(intervals)


def merge_short_intervals(intervals: list[tuple[float, float]], max_gap: float = 0.25) -> list[tuple[float, float]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def transcribe_interval(
    source_wav: Path,
    start: float,
    end: float,
    transcriber,
    ffmpeg_path: str,
    temp_dir: Path,
    index: int,
) -> str:
    chunk_path = temp_dir / f"speech_{index:04d}.wav"
    cmd = [
        ffmpeg_path,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{max(0.1, end - start):.3f}",
        "-i",
        str(source_wav),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(chunk_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **hidden_subprocess_kwargs())
    return strip_ivr_prompt(transcriber(chunk_path))


def transcribe_channel_timeline(
    wav_path: Path,
    role: str,
    channel: str,
    transcriber,
    ffmpeg_path: str,
    duration: float,
    temp_dir: Path,
) -> tuple[str, list[dict]]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    intervals = detect_speech_intervals(wav_path, ffmpeg_path, duration)
    segments = []
    texts = []
    for index, (start, end) in enumerate(intervals):
        text = transcribe_interval(wav_path, start, end, transcriber, ffmpeg_path, temp_dir, index)
        if not has_meaningful_text(text):
            continue
        segment = {
            "start": round(start, 3),
            "end": round(end, 3),
            "role": role,
            "channel": channel,
            "text": text,
        }
        segments.append(segment)
        texts.append(text)
    return normalize_text("".join(texts)), segments


def transcribe_file_stereo_roles(
    audio_path: Path,
    transcriber,
    ffmpeg_path: str,
    chunk_seconds: int = 30,
    left_role: str = "\u987e\u5ba2",
    right_role: str = "\u5ba2\u670d",
    asr_model: str = MODEL_NAME,
) -> dict:
    ffprobe_path = find_ffprobe(ffmpeg_path)
    duration = audio_duration(audio_path, ffprobe_path)
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        left_path = temp_path / "left.wav"
        right_path = temp_path / "right.wav"
        extract_channel(audio_path, left_path, ffmpeg_path, 0)
        extract_channel(audio_path, right_path, ffmpeg_path, 1)
        left_text, left_segments = transcribe_channel_timeline(
            left_path, left_role, "left", transcriber, ffmpeg_path, duration, temp_path / "left_chunks"
        )
        right_text, right_segments = transcribe_channel_timeline(
            right_path, right_role, "right", transcriber, ffmpeg_path, duration, temp_path / "right_chunks"
        )

    channels = [
        {"channel": "left", "role": left_role, "text": left_text, "segments": left_segments},
        {"channel": "right", "role": right_role, "text": right_text, "segments": right_segments},
    ]
    timeline = []
    for item in channels:
        for segment in item["segments"]:
            text = strip_ivr_prompt(segment.get("text", ""))
            if not has_meaningful_text(text):
                continue
            timeline.append(
                {
                    "start": segment.get("start", 0),
                    "end": segment.get("end", 0),
                    "role": item["role"],
                    "channel": item["channel"],
                    "text": text,
                }
            )
    role_order = {left_role: 0, right_role: 1}
    timeline.sort(key=lambda item: (float(item.get("start") or 0), role_order.get(item["role"], 9)))
    role_text = "\n".join(
        f"{fmt_ts(item['start'])}-{fmt_ts(item['end'])}\u3010{item['role']}\u3011{item['text']}"
        for item in timeline
    )
    return {
        "call_id": audio_path.stem,
        "audio_file": str(audio_path),
        "asr_model": asr_model,
        "duration": duration,
        "text": role_text,
        "plain_text": normalize_text("".join(item["text"] for item in channels)),
        "stereo_roles": True,
        "channels": channels,
        "timeline": timeline,
    }


def iter_audio_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".aac", ".mp4"}
    )


def main() -> int:
    customer_role = "\u987e\u5ba2"
    agent_role = "\u5ba2\u670d"
    parser = argparse.ArgumentParser(description="Transcribe local audio files.")
    parser.add_argument("--input", required=True, help="Audio file or directory.")
    parser.add_argument("--output-dir", default="transcripts", help="Output transcript directory.")
    parser.add_argument("--engine", choices=["whisper", "sensevoice", "aliyun"], default="sensevoice")
    parser.add_argument("--model", default=MODEL_NAME, help="FunASR model name or local path.")
    parser.add_argument("--whisper-model", default=CCD_WHISPER_BASE, help="Whisper model path or name.")
    parser.add_argument("--chunk-seconds", type=int, default=30, help="Timestamp chunk size for local chunking.")
    parser.add_argument("--ffmpeg", help="ffmpeg executable path.")
    parser.add_argument("--stereo-roles", action="store_true", help="Split stereo audio into left/right role text.")
    parser.add_argument("--left-role", default=customer_role, help="Role label for left channel. Default: customer.")
    parser.add_argument("--right-role", default=agent_role, help="Role label for right channel. Default: agent.")
    parser.add_argument("--aliyun-api-key", default="", help="Aliyun DashScope API key. Defaults to DASHSCOPE_API_KEY.")
    parser.add_argument("--aliyun-model", default="paraformer-v2", help="Aliyun ASR model.")
    parser.add_argument(
        "--aliyun-endpoint",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1/audio/transcriptions",
        help="Aliyun OpenAI-compatible audio transcription endpoint.",
    )
    args = parser.parse_args()

    ffmpeg_path = find_ffmpeg(args.ffmpeg)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = iter_audio_files(Path(args.input))
    if not files:
        raise SystemExit("No audio files found.")

    if args.engine == "sensevoice":
        print(f"[ASR] loading model: {args.model}")
        model = load_model(args.model)
        transcriber = lambda wav_path: transcribe_wav(wav_path, model)
        asr_model = args.model
    elif args.engine == "aliyun":
        aliyun_config = {
            "api_key": args.aliyun_api_key,
            "model": args.aliyun_model,
            "endpoint": args.aliyun_endpoint,
        }
        print(f"[ASR] using Aliyun model: {args.aliyun_model}")
        transcriber = lambda wav_path: transcribe_wav_aliyun(wav_path, aliyun_config)
        asr_model = args.aliyun_model
    else:
        print(f"[ASR] loading whisper model: {args.whisper_model}")
        model = load_whisper_model(args.whisper_model)
        transcriber = None
        asr_model = args.whisper_model

    for audio_path in files:
        print(f"[ASR] transcribing: {audio_path}")
        if args.engine in {"sensevoice", "aliyun"}:
            if args.stereo_roles:
                data = transcribe_file_stereo_roles(
                    audio_path,
                    transcriber,
                    ffmpeg_path,
                    chunk_seconds=args.chunk_seconds,
                    left_role=args.left_role,
                    right_role=args.right_role,
                    asr_model=asr_model,
                )
            else:
                data = transcribe_file(
                    audio_path,
                    transcriber,
                    ffmpeg_path,
                    chunk_seconds=args.chunk_seconds,
                    asr_model=asr_model,
                )
        else:
            data = transcribe_file_whisper(audio_path, model)
        json_path = output_dir / f"{audio_path.stem}.json"
        txt_path = output_dir / f"{audio_path.stem}.txt"
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        txt_path.write_text(data["text"], encoding="utf-8")
        print(f"[OK] {audio_path.name}: {len(data['text'])} chars -> {json_path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MODELSCOPE_CACHE", str(Path.home() / ".cache" / "modelscope"))
    raise SystemExit(main())
