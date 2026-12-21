import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import jiwer
import numpy as np
from faster_whisper import WhisperModel

try:
    from src.eval.evaluate import normalize_text
except Exception:
    import re
    def normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".mpeg", ".ogg", ".flac"}

# Generic ECE bilingual steering prompt (avoid copying test-clip sentences verbatim)
GENERIC_ECE_PROMPT = (
    "यह engineering lecture है जिसमें Signals and Systems, Electronics, और "
    "Communication Systems के technical terms जैसे Fourier transform, Laplace transform, "
    "frequency domain, bandwidth, sampling theorem, modulation, demodulation, "
    "transmitter, receiver, wireless channel, noise, interference, fading, "
    "signal-to-noise ratio, bit rate, symbol rate, MOSFET, amplifier, filter आते हैं।"
)

HOTWORDS = (
    "Fourier transform, Laplace transform, frequency domain, bandwidth, "
    "modulation, demodulation, transmitter, receiver, wireless channel, "
    "interference, fading, Gaussian noise, AWGN, BPSK, QPSK, QAM, "
    "phase shift keying, amplitude modulation, bit rate, symbol rate, "
    "SNR, MOSFET, amplifier, filter"
)


def load_audio_ffmpeg(path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode audio via FFmpeg to 16 kHz mono float32 (bypasses PyAV on Python 3.14)."""
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0",
        "-i", str(path),
        "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le", "-ar", str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def find_clips(raw_dir: Path, include_en_check: bool) -> List[Path]:
    clips: List[Path] = []
    hi_dir = raw_dir / "hi"
    if hi_dir.exists():
        clips.extend(
            sorted(p for p in hi_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
        )
    if include_en_check:
        en_dir = raw_dir / "en"
        if en_dir.exists():
            en_clips = sorted(
                p for p in en_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
            )
            clips.extend(en_clips[:2])
    return clips


def load_reference(labels_dir: Path, stem: str) -> Optional[str]:
    label_path = labels_dir / f"{stem}.json"
    if not label_path.exists():
        return None
    try:
        data = json.loads(label_path.read_text(encoding="utf-8"))
        return str(data.get("reference_text", "")).strip() or None
    except Exception:
        return None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="A/B test faster-whisper prompting on Hindi + EN clips.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--model", type=str, default="small", help="e.g. small or medium")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--include-en-check", action="store_true", help="Also probe 2 clean EN clips.")
    parser.add_argument("--out", type=Path, default=Path("outputs/asr_prompt_ab.json"))
    args = parser.parse_args()

    clips = find_clips(args.raw_dir, args.include_en_check)
    if not clips:
        print(f"No audio clips found under {args.raw_dir}/hi")
        return

    print(f"Loading faster-whisper model='{args.model}' (cpu, int8)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    configs: Dict[str, dict] = {
        "baseline": {
            "initial_prompt": None,
            "hotwords": None,
            "condition_on_previous_text": True,
        },
        "generic_prompt": {
            "initial_prompt": GENERIC_ECE_PROMPT,
            "hotwords": None,
            "condition_on_previous_text": False,
        },
        "hotwords_only": {
            "initial_prompt": None,
            "hotwords": HOTWORDS,
            "condition_on_previous_text": False,
        },
        "prompt_plus_hotwords": {
            "initial_prompt": GENERIC_ECE_PROMPT,
            "hotwords": HOTWORDS,
            "condition_on_previous_text": False,
        },
    }

    report: Dict[str, dict] = {"model": args.model, "beam_size": args.beam_size, "configs": {}}

    for cfg_name, cfg in configs.items():
        print(f"\n=== Config: {cfg_name} ===")
        hi_wers, hi_cers = [], []
        cfg_rows = []

        for clip in clips:
            audio = load_audio_ffmpeg(clip)
            segs, info = model.transcribe(
                audio,
                language=None,
                vad_filter=True,
                beam_size=args.beam_size,
                initial_prompt=cfg["initial_prompt"],
                hotwords=cfg["hotwords"],
                condition_on_previous_text=cfg["condition_on_previous_text"],
            )
            seg_list = list(segs)
            hyp_text = " ".join(s.text.strip() for s in seg_list).strip()
            ref_text = load_reference(args.labels_dir, clip.stem)

            wer_val = cer_val = None
            if ref_text:
                n_ref = normalize_text(ref_text)
                n_hyp = normalize_text(hyp_text)
                wer_val = jiwer.wer(n_ref, n_hyp)
                cer_val = jiwer.cer(n_ref, n_hyp)
                if clip.parent.name == "hi":
                    hi_wers.append(wer_val)
                    hi_cers.append(cer_val)

            score_str = (
                f"WER={wer_val*100:6.2f}% CER={cer_val*100:6.2f}%"
                if wer_val is not None
                else "no_label"
            )
            print(f"  [{clip.stem}] lang={info.language} {score_str} | {hyp_text[:180]}")
            cfg_rows.append({
                "clip": clip.stem,
                "folder": clip.parent.name,
                "detected_language": info.language,
                "wer": round(wer_val, 4) if wer_val is not None else None,
                "cer": round(cer_val, 4) if cer_val is not None else None,
                "text": hyp_text,
            })

        avg_wer = (sum(hi_wers) / len(hi_wers) * 100) if hi_wers else None
        avg_cer = (sum(hi_cers) / len(hi_cers) * 100) if hi_cers else None
        if avg_wer is not None:
            print(f"  --> Hindi Avg: WER={avg_wer:.2f}% | CER={avg_cer:.2f}%")
        report["configs"][cfg_name] = {
            "hindi_avg_wer_pct": round(avg_wer, 2) if avg_wer is not None else None,
            "hindi_avg_cer_pct": round(avg_cer, 2) if avg_cer is not None else None,
            "clips": cfg_rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()