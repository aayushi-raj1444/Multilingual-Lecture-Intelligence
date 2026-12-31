import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.asr.transcribe import load_audio_ffmpeg, transcribe_stream  # noqa: E402
from src.audio.features import extract_segment_features  # noqa: E402
from src.audio.slicer import save_audio_slice  # noqa: E402
from src.reliability.check import evaluate_lecture_output  # noqa: E402
from src.schema import LectureOutput  # noqa: E402

SUPPORTED_AUDIO_TYPES = [
    "mp3",
    "wav",
    "m4a",
    "mpeg",
    "mpg",
    "ogg",
    "opus",
    "flac",
    "aac",
]

st.set_page_config(
    page_title="Multilingual Lecture Intelligence — NEBULA",
    page_icon="🎧",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def _get_whisper_model(
    model_name: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
):
    from faster_whisper import WhisperModel

    threads = max(1, os.cpu_count() or 4)
    return WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        cpu_threads=threads,
    )


def _confidence_band(score: Optional[float]) -> str:
    if score is None:
        return "N/A"
    if score >= 0.75:
        return "HIGH"
    if score >= 0.45:
        return "MEDIUM"
    return "LOW"


def _load_lecture_into_state(
    lecture: LectureOutput,
    source_key: str,
    force: bool = False,
) -> None:
    if not force and st.session_state.get("loaded_source_key") == source_key:
        return
    st.session_state["loaded_source_key"] = source_key
    st.session_state["lecture_data"] = lecture.model_dump()
    st.session_state["approved_indices"] = {
        idx for idx, seg in enumerate(lecture.segments) if seg.status == "accepted"
    }
    st.session_state["editing_indices"] = set()
    st.session_state["session_reviewed_indices"] = set()


def _find_output_jsons() -> list[Path]:
    outputs_dir = REPO_ROOT / "outputs"
    if not outputs_dir.exists():
        return []
    return sorted(outputs_dir.rglob("*.json"))


def _run_streaming_transcription(
    uploaded_file,
    model_name: str,
    beam_size: int,
    use_preprocess: bool,
    status_box,
) -> Optional[LectureOutput]:
    from pipeline import run_preprocess

    suffix = Path(uploaded_file.name).suffix or ".wav"
    lecture_id = Path(uploaded_file.name).stem
    work_dir = Path(tempfile.mkdtemp(prefix="nebula_ui_"))
    audio_path = work_dir / f"{lecture_id}{suffix}"
    audio_path.write_bytes(uploaded_file.getvalue())

    status_box.write(f"Loading `faster-whisper` ({model_name}, int8)...")
    model = _get_whisper_model(model_name=model_name)

    audio_array = None
    acoustic_stats = None
    if use_preprocess:
        status_box.write("Running audio preprocessing...")
        with tempfile.TemporaryDirectory(prefix="nebula_prep_") as tmp_dir:
            audio_array, acoustic_stats = run_preprocess(audio_path, Path(tmp_dir))
    else:
        audio_array = load_audio_ffmpeg(audio_path)

    # Live progress placeholders inside st.status
    lang_box = st.empty()
    progress_bar = st.progress(0.0)
    live_area = st.container()

    duration = 1.0
    final_output: Optional[LectureOutput] = None

    for event in transcribe_stream(
        audio_path=audio_path,
        model=model,
        model_name=model_name,
        beam_size=beam_size,
        preprocessed=use_preprocess,
        audio_array=audio_array,
        lecture_id=lecture_id,
    ):
        event_type = event.get("type")

        if event_type == "metadata":
            lang = event.get("detected_language") or "unknown"
            prob = event.get("language_probability")
            prob_str = f"{prob:.2%}" if prob is not None else "N/A"
            duration = event.get("duration_sec") or 1.0
            lang_box.info(
                f"**Detected Language:** `{lang.upper()}` (confidence: {prob_str}) "
                f"| **Duration:** {duration:.1f}s"
            )

        elif event_type == "segment":
            seg = event["segment"]
            progress = min(max(seg.end / duration, 0.0), 1.0)
            progress_bar.progress(progress)
            live_area.markdown(f"**[{seg.start:.2f}s – {seg.end:.2f}s]** {seg.text}")

        elif event_type == "result":
            final_output = event["output"]
            progress_bar.progress(1.0)

    # Attach acoustic stats, per-segment slices, and reliability/confidence scores
    if final_output is not None and final_output.status == "success":
        if acoustic_stats is not None:
            final_output.acoustic_stats = acoustic_stats

        if audio_array is not None:
            audio_duration = len(audio_array) / 16000.0
            slice_dir = Path("temp") / "audio_slices" / lecture_id
            for index, seg in enumerate(final_output.segments, start=1):
                if seg.end <= seg.start or seg.start >= audio_duration:
                    continue
                try:
                    feats = extract_segment_features(
                        audio=audio_array,
                        start=seg.start,
                        end=seg.end,
                        text=seg.text or "",
                        sample_rate=16000,
                    )
                    seg.acoustic_stats = feats["acoustic_stats"]
                    seg.zcr = feats["zcr"]
                    seg.speech_rate_wps = feats["speech_rate_wps"]
                except Exception:
                    pass
                try:
                    seg.audio_slice_path = save_audio_slice(
                        audio=audio_array,
                        start=seg.start,
                        end=seg.end,
                        output_dir=slice_dir,
                        segment_index=index,
                        sample_rate=16000,
                    )
                except Exception:
                    seg.audio_slice_path = None

        try:
            final_output = evaluate_lecture_output(final_output, run_nlp=True)
        except Exception as exc:
            st.warning(f"Optional reliability/NLP check skipped: {exc}")

    return final_output


# --- Header ---
st.title("Multilingual Lecture Intelligence")
st.subheader("NEBULA — Human-in-the-Loop Verification UI")
st.caption(
    "Upload a lecture audio file for live streaming transcription or load a processed JSON "
    "to inspect confidence separately from validation, review conflicts, and export Final Verified JSON."
)

# --- Sidebar: Load Audio or JSON ---
with st.sidebar:
    st.header("1. Load Lecture")
    input_mode = st.radio(
        "Input Source",
        ["Upload Audio File", "Load Processed JSON"],
        index=0,
    )

    if input_mode == "Upload Audio File":
        audio_upload = st.file_uploader(
            "Upload Lecture Audio",
            type=SUPPORTED_AUDIO_TYPES,
            help="Supports .mp3, .wav, .m4a, .mpeg, .mpg, .ogg, .opus, .flac, .aac",
        )

        st.markdown("**Speed & Pipeline Settings**")
        model_name = st.selectbox(
            "Whisper Model",
            ["tiny", "base", "small"],
            index=1,
            help="'tiny' = fastest (~5x), 'base' = balanced (~2-3x), 'small' = highest accuracy (slower on CPU).",
        )
        fast_decode = st.checkbox(
            "Fast Decoding (beam_size=1)",
            value=True,
            help="2-3x faster on CPU than beam_size=5.",
        )
        use_preprocess = st.checkbox(
            "Enable Audio Preprocessing",
            value=True,
            help="Uncheck for faster raw transcription.",
        )

        if audio_upload is not None:
            st.audio(audio_upload)
            if st.button("Process Audio", type="primary", use_container_width=True):
                with st.status("Transcribing lecture...", expanded=True) as status:
                    try:
                        result = _run_streaming_transcription(
                            audio_upload,
                            model_name=model_name,
                            beam_size=1 if fast_decode else 5,
                            use_preprocess=use_preprocess,
                            status_box=status,
                        )
                        if result is None or result.status != "success":
                            status.update(label="Transcription failed", state="error")
                            err_msg = result.error if result else "No output returned"
                            st.error(f"Pipeline returned error: {err_msg}")
                        else:
                            source_key = (
                                f"audio:{audio_upload.name}:{audio_upload.size}"
                                f":{model_name}:{fast_decode}:{use_preprocess}"
                            )
                            _load_lecture_into_state(result, source_key, force=True)
                            status.update(label="Transcription complete!", state="complete")
                            st.rerun()
                    except Exception as exc:
                        status.update(label="Transcription error", state="error")
                        st.error(f"Audio processing failed: {exc}")
    else:
        uploaded_json = st.file_uploader("Upload LectureOutput JSON", type=["json"])

        existing_jsons = _find_output_jsons()
        selected_path: Optional[Path] = None
        if existing_jsons:
            rel_options = [str(p.relative_to(REPO_ROOT)) for p in existing_jsons]
            chosen = st.selectbox("Or select from outputs/", ["(None)"] + rel_options)
            if chosen != "(None)":
                selected_path = REPO_ROOT / chosen

        if uploaded_json is not None:
            try:
                lecture = LectureOutput.model_validate_json(
                    uploaded_json.getvalue().decode("utf-8")
                )
                _load_lecture_into_state(lecture, f"upload:{uploaded_json.name}")
            except Exception as exc:
                st.error(f"Invalid LectureOutput JSON: {exc}")
        elif selected_path is not None and selected_path.is_file():
            try:
                lecture = LectureOutput.model_validate_json(
                    selected_path.read_text(encoding="utf-8")
                )
                _load_lecture_into_state(lecture, f"file:{selected_path}")
            except Exception as exc:
                st.error(f"Could not load {selected_path.name}: {exc}")

if "lecture_data" not in st.session_state:
    st.info(
        "Upload a lecture audio file (.mp3, .wav, .mpeg, .m4a, etc.) or load a processed JSON "
        "from the sidebar to begin."
    )
    st.stop()

data: dict = st.session_state["lecture_data"]
segments: list[dict] = data.get("segments", [])
conflicts: list[dict] = data.get("conflicts", [])
approved_indices: set[int] = st.session_state["approved_indices"]
editing_indices: set[int] = st.session_state["editing_indices"]
session_reviewed_indices: set[int] = st.session_state["session_reviewed_indices"]

flagged_indices = [
    i for i, s in enumerate(segments) if s.get("status") == "needs_review"
]
accepted_count = sum(1 for s in segments if s.get("status") == "accepted")

# Prepare validated JSON payload once for both top bar and Export tab
data["review_required"] = len(flagged_indices) > 0
validation_error: Optional[str] = None
try:
    validated_output = LectureOutput.model_validate(data)
    export_json = validated_output.model_dump_json(indent=2)
    export_filename = f"{validated_output.lecture_id}_verified.json"
except Exception as exc:
    validation_error = str(exc)
    export_json = json.dumps(data, indent=2, ensure_ascii=False)
    export_filename = f"{data.get('lecture_id', 'lecture')}_verified.json"

# --- Top Summary Metrics + Always-Visible Download Button ---
m1, m2, m3, m4, m5, m6 = st.columns([1.2, 0.9, 1.2, 1.0, 0.9, 1.5])
m1.metric("Lecture ID", data.get("lecture_id", "—"))
m2.metric("Language", str(data.get("detected_language") or "—").upper())
m3.metric("Auto/Verified Accepted", f"{accepted_count}/{len(segments)}")
m4.metric("Pending Review", len(flagged_indices))
m5.metric("Conflicts", len(conflicts))
with m6:
    st.download_button(
        label="Download JSON",
        data=export_json.encode("utf-8"),
        file_name=export_filename,
        mime="application/json",
        type="primary",
        use_container_width=True,
        key="download_json_top",
    )

tab_review, tab_conflicts, tab_export = st.tabs(
    [
        f"Review Queue ({len(flagged_indices)})",
        f"Conflicts & Evidence ({len(conflicts)})",
        "Full Transcript & Export JSON",
    ]
)

# --- Tab 1: Review Queue (Confidence Separate from Validation) ---
with tab_review:
    show_all = st.checkbox("Show all segments (including accepted)", value=False)
    if show_all:
        display_indices = list(range(len(segments)))
    else:
        display_indices = sorted(set(flagged_indices) | session_reviewed_indices)

    if not display_indices:
        st.success("All segments are verified/accepted. Ready to export Final Verified JSON.")

    for idx in display_indices:
        seg = segments[idx]
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        status = seg.get("status", "pending")
        conf_score = seg.get("confidence_score")
        conf_band = _confidence_band(conf_score)
        is_approved = status == "accepted" and idx not in editing_indices

        with st.container(border=True):
            st.subheader(f"Segment #{idx + 1}  [{start:.2f}s – {end:.2f}s]")

            # Display Confidence SEPARATELY from Validation Status
            col_conf, col_val = st.columns(2)
            with col_conf:
                st.markdown("**Confidence (Model + Acoustic + Glossary + Pass)**")
                score_str = f"{conf_score:.3f}" if conf_score is not None else "N/A"
                st.write(f"Score: `{score_str}`  |  Band: **{conf_band}**")
                if seg.get("confidence_breakdown"):
                    with st.expander("Confidence breakdown"):
                        st.json(seg["confidence_breakdown"])

            with col_val:
                st.markdown("**Validation Status (Independent Rules)**")
                if status == "accepted":
                    st.success("Status: ACCEPTED")
                else:
                    st.error(f"Status: {status.upper()}")
                if seg.get("null_reason"):
                    st.warning(f"Null Reason: {seg['null_reason']}")
                if seg.get("flag_reason"):
                    st.write(f"Flag Reason: `{seg['flag_reason']}`")
                if seg.get("terminology_suggestions"):
                    st.write("Terminology Suggestions:")
                    for sug in seg["terminology_suggestions"]:
                        st.caption(
                            f"• `{sug.get('raw')}` → **{sug.get('suggested_term')}** "
                            f"(score: {sug.get('score')})"
                        )

            # Audio slice playback if available
            slice_path = seg.get("audio_slice_path")
            if slice_path:
                full_slice = Path(slice_path)
                if not full_slice.is_absolute():
                    full_slice = REPO_ROOT / slice_path
                if full_slice.is_file():
                    st.audio(str(full_slice))

            # Reviewer Edit + Approve / Edit Segment buttons
            current_text = seg.get("text") if seg.get("text") is not None else ""
            edited_text = st.text_area(
                "Transcript text (edit if needed):",
                value=current_text,
                key=f"edit_seg_{idx}",
                height=80,
                disabled=is_approved,
                placeholder="Segment text is null (silent/unreadable). Enter verified text or keep blank.",
            )

            btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 3.6])
            with btn_col1:
                if st.button(
                    "Approve Segment",
                    key=f"approve_seg_{idx}",
                    type="primary",
                    disabled=is_approved,
                ):
                    cleaned = edited_text.strip()
                    seg["text"] = cleaned if cleaned else None
                    if cleaned:
                        seg["null_reason"] = None
                    seg["status"] = "accepted"
                    seg["flag_reason"] = None
                    approved_indices.add(idx)
                    session_reviewed_indices.add(idx)
                    editing_indices.discard(idx)
                    data["review_required"] = any(
                        s.get("status") == "needs_review" for s in segments
                    )
                    st.rerun()

            with btn_col2:
                if st.button(
                    "Edit Segment",
                    key=f"reedit_seg_{idx}",
                    disabled=not is_approved,
                ):
                    seg["status"] = "needs_review"
                    editing_indices.add(idx)
                    approved_indices.discard(idx)
                    data["review_required"] = True
                    st.rerun()

            with btn_col3:
                if is_approved:
                    st.caption("Approved by reviewer. Click **Edit Segment** to modify.")
                elif idx in editing_indices:
                    st.caption("Editing mode enabled. Update text and click **Approve Segment**.")

# --- Tab 2: Conflicts + Evidence Side by Side ---
with tab_conflicts:
    if not conflicts:
        st.info("No conflicts detected for this lecture.")
    else:
        for c_idx, conflict in enumerate(conflicts, start=1):
            c_start = conflict.get("start")
            c_end = conflict.get("end")
            ts_label = (
                f"[{c_start:.2f}s – {c_end:.2f}s]"
                if c_start is not None and c_end is not None
                else "[timestamp N/A]"
            )
            with st.container(border=True):
                st.markdown(
                    f"**Conflict #{c_idx}** — `{conflict.get('conflict_type')}` "
                    f"| Severity: **{str(conflict.get('severity', 'medium')).upper()}** "
                    f"| {ts_label}"
                )
                st.write(conflict.get("explanation", ""))

                left_col, right_col = st.columns(2)
                with left_col:
                    st.markdown(f"**Left ({conflict.get('left_source', 'left')})**")
                    st.code(str(conflict.get("left_value")), language="text")
                with right_col:
                    st.markdown(f"**Right ({conflict.get('right_source', 'right')})**")
                    st.code(str(conflict.get("right_value")), language="text")

                if conflict.get("source_text"):
                    st.caption(f"Evidence: {conflict['source_text']}")
                if conflict.get("similarity") is not None:
                    st.caption(f"Similarity: {conflict['similarity']}%")

# --- Tab 3: Full Transcript & Export Final Verified JSON ---
with tab_export:
    st.subheader("Full Transcript")
    if segments:
        for idx, seg in enumerate(segments, start=1):
            seg_text = seg.get("text") or f"*(null — {seg.get('null_reason') or 'unreadable'})*"
            st.markdown(
                f"**#{idx} [{seg.get('start', 0.0):.2f}s – {seg.get('end', 0.0):.2f}s]** {seg_text}"
            )
    else:
        st.caption("No transcript segments available.")

    st.divider()
    st.subheader("Export Final Verified JSON")
    remaining = sum(1 for s in segments if s.get("status") == "needs_review")
    if remaining > 0:
        st.warning(
            f"{remaining} segment(s) still marked `needs_review`. "
            "You can still export, or approve them in the Review Queue first."
        )
    else:
        st.success("All segments verified! Ready to download Final Verified JSON.")

    if validation_error:
        st.warning(f"Schema validation warning (exporting raw JSON): {validation_error}")

    st.download_button(
        label="Download Final Verified JSON",
        data=export_json.encode("utf-8"),
        file_name=export_filename,
        mime="application/json",
        type="primary",
        key="download_json_tab",
    )
    with st.expander("Preview Final Verified JSON"):
        st.code(export_json, language="json")