import inspect
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    page_title="Multilingual Lecture Intelligence GÇö NEBULA",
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


def _load_lecture_into_state(lecture: LectureOutput, source_key: str) -> None:
    if st.session_state.get("loaded_source_key") == source_key:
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


def _run_pipeline_on_uploaded_audio(
    uploaded_file,
    model_name: str,
    beam_size: int,
    use_preprocess: bool,
    compare_raw: bool,
    status_box,
) -> LectureOutput:
    from pipeline import process_file

    t0 = time.perf_counter()
    status_box.write(f"1/3 Loading `faster-whisper` ({model_name}, int8)...")
    model = _get_whisper_model(model_name=model_name)
    t1 = time.perf_counter()
    status_box.write(f"Model ready in {t1 - t0:.1f}s.")

    suffix = Path(uploaded_file.name).suffix or ".wav"
    lecture_id = Path(uploaded_file.name).stem
    work_dir = Path(tempfile.mkdtemp(prefix="nebula_ui_"))
    audio_path = work_dir / f"{lecture_id}{suffix}"
    out_json_path = work_dir / f"{lecture_id}.json"
    audio_path.write_bytes(uploaded_file.getvalue())

    status_box.write(
        f"2/3 Running pipeline (preprocess={use_preprocess}, beam_size={beam_size}, "
        f"compare_raw={compare_raw})..."
    )

    kwargs = {
        "audio_path": audio_path,
        "model": model,
        "output_path": out_json_path,
        "lecture_id": lecture_id,
        "use_preprocess": use_preprocess,
    }
    sig = inspect.signature(process_file)
    if "model_name" in sig.parameters:
        kwargs["model_name"] = model_name
    if "beam_size" in sig.parameters:
        kwargs["beam_size"] = beam_size
    if "compare_raw" in sig.parameters:
        kwargs["compare_raw"] = compare_raw

    result = process_file(**kwargs)
    t2 = time.perf_counter()
    status_box.write(f"3/3 Finished in {t2 - t1:.1f}s (total {t2 - t0:.1f}s).")
    return result


# --- Header ---
st.title("Multilingual Lecture Intelligence")
st.subheader("NEBULA GÇö Human-in-the-Loop Verification UI")
st.caption(
    "Upload a lecture audio file or load a processed JSON to inspect confidence separately "
    "from validation, compare conflicts side by side, edit/approve segments, and export Final Verified JSON."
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
        compare_raw = st.checkbox(
            "Compare Raw vs. Preprocessed (2+ù slower)",
            value=False,
            help="Runs Whisper twice to detect two-pass conflicts.",
        )

        if audio_upload is not None:
            st.audio(audio_upload)
            if st.button("Process Audio", type="primary", use_container_width=True):
                with st.status(f"Processing {audio_upload.name}...", expanded=True) as status_box:
                    try:
                        result = _run_pipeline_on_uploaded_audio(
                            audio_upload,
                            model_name=model_name,
                            beam_size=1 if fast_decode else 5,
                            use_preprocess=use_preprocess,
                            compare_raw=compare_raw,
                            status_box=status_box,
                        )
                        if result.status != "success":
                            status_box.update(label="Processing failed", state="error")
                            st.error(f"Pipeline returned error: {result.error}")
                        else:
                            source_key = (
                                f"audio:{audio_upload.name}:{audio_upload.size}"
                                f":{model_name}:{fast_decode}:{use_preprocess}:{compare_raw}"
                            )
                            _load_lecture_into_state(result, source_key)
                            status_box.update(label="Processing complete!", state="complete")
                            st.rerun()
                    except Exception as exc:
                        status_box.update(label="Processing error", state="error")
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

# --- Top Summary Metrics ---
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Lecture ID", data.get("lecture_id", "GÇö"))
m2.metric("Language", str(data.get("detected_language") or "GÇö").upper())
m3.metric("Auto/Verified Accepted", f"{accepted_count}/{len(segments)}")
m4.metric("Pending Review", len(flagged_indices))
m5.metric("Conflicts", len(conflicts))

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
            st.subheader(f"Segment #{idx + 1}  [{start:.2f}s GÇô {end:.2f}s]")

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
                            f"GÇó `{sug.get('raw')}` GåÆ **{sug.get('suggested_term')}** "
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
                f"[{c_start:.2f}s GÇô {c_end:.2f}s]"
                if c_start is not None and c_end is not None
                else "[timestamp N/A]"
            )
            with st.container(border=True):
                st.markdown(
                    f"**Conflict #{c_idx}** GÇö `{conflict.get('conflict_type')}` "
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
    st.subheader("Export Final Verified JSON")
    remaining = sum(1 for s in segments if s.get("status") == "needs_review")
    if remaining > 0:
        st.warning(
            f"{remaining} segment(s) still marked `needs_review`. "
            "You can still export, or approve them in the Review Queue first."
        )
    else:
        st.success("All segments verified! Ready to download Final Verified JSON.")

    data["review_required"] = remaining > 0
    try:
        validated_output = LectureOutput.model_validate(data)
        verified_json = validated_output.model_dump_json(indent=2)
        st.download_button(
            label="Download Final Verified JSON",
            data=verified_json.encode("utf-8"),
            file_name=f"{validated_output.lecture_id}_verified.json",
            mime="application/json",
            type="primary",
        )
        with st.expander("Preview Final Verified JSON"):
            st.code(verified_json, language="json")
    except Exception as exc:
        st.error(f"Schema validation error before export: {exc}")
