
import json
from pathlib import Path

import streamlit as st

from src.db.storage import (
    DEFAULT_DB_PATH,
    get_lectures,
    get_segments,
    update_segment_review,
    get_segment_evidence,
)

st.set_page_config(
    page_title="NEBULA | Lecture Review",
    page_icon="🎧",
    layout="wide",
)

st.title("NEBULA — Lecture Intelligence")
st.caption("Human-in-the-loop audio transcription review")

DB_PATH = DEFAULT_DB_PATH


@st.cache_data(ttl=5)
def load_lectures():
    return get_lectures(DB_PATH)


@st.cache_data(ttl=5)
def load_segments(lecture_id):
    return get_segments(lecture_id, DB_PATH)


lectures = load_lectures()

if not lectures:
    st.warning("No lectures found in the database.")
    st.info("Run the audio pipeline first to populate SQLite.")
    st.stop()

lecture_ids = [item["lecture_id"] for item in lectures]

selected_lecture = st.sidebar.selectbox(
    "Select lecture",
    lecture_ids,
)

lecture = next(
    item for item in lectures
    if item["lecture_id"] == selected_lecture
)

st.subheader(f"Lecture: {selected_lecture}")

col1, col2, col3 = st.columns(3)
col1.metric("Language", lecture.get("detected_language") or "Unknown")
col2.metric("Processing status", lecture.get("status", "Unknown"))
col3.metric(
    "Preprocessed",
    "Yes" if lecture.get("preprocessed") else "No",
)

segments = load_segments(selected_lecture)

if not segments:
    st.warning("No segments found for this lecture.")
    st.stop()

# Load conflict/evidence information from the SQLite evidence extension.
evidence_by_id = {}

for segment in segments:
    segment_id = segment.get("id")
    if segment_id is not None:
        try:
            evidence_by_id[segment_id] = get_segment_evidence(
                segment_id,
                DB_PATH,
            )
        except Exception:
            evidence_by_id[segment_id] = None


# Reviewer status filter.
review_filter = st.sidebar.selectbox(
    "Reviewer status filter",
    ["Needs review / Pending", "All segments", "Verified", "Accepted"],
)

if review_filter == "Needs review / Pending":
    visible_segments = [
        s for s in segments
        if s.get("status") in ("pending", "needs_review")
    ]
elif review_filter == "Verified":
    visible_segments = [
        s for s in segments if s.get("status") == "verified"
    ]
elif review_filter == "Accepted":
    visible_segments = [
        s for s in segments if s.get("status") == "accepted"
    ]
else:
    visible_segments = segments

st.write(
    f"Showing {len(visible_segments)} of {len(segments)} segments."
)

# Final Verified JSON export.
verified_segments = [
    s for s in segments if s.get("status") == "verified"
]

verified_export = {
    "lecture_id": selected_lecture,
    "detected_language": lecture.get("detected_language"),
    "total_verified_segments": len(verified_segments),
    "segments": [],
}

for segment in verified_segments:
    segment_id = segment.get("id")
    evidence_data = evidence_by_id.get(segment_id) if segment_id is not None else None

    verified_export["segments"].append({
        "segment_index": segment.get("segment_index"),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "text": segment.get("text"),
        "review_status": segment.get("status"),
        "confidence_score": segment.get("confidence_score"),
        "validation_status": segment.get("validation_status"),
        "conflicts": (
            evidence_data.get("conflicts", [])
            if evidence_data else []
        ),
        "evidence": (
            evidence_data.get("evidence", {})
            if evidence_data else {}
        ),
        "pass_source": (
            evidence_data.get("pass_source")
            if evidence_data else None
        ),
    })

st.divider()
st.subheader("Final Verified JSON")

st.write(
    f"{len(verified_segments)} verified segments available for export."
)

st.download_button(
    label="Download Final Verified JSON",
    data=json.dumps(verified_export, ensure_ascii=False, indent=2),
    file_name=f"{selected_lecture}_final_verified.json",
    mime="application/json",
    disabled=len(verified_segments) == 0,
)

st.divider()
st.subheader("Segment Review")

for segment in visible_segments:
    index = segment["segment_index"]
    segment_id = segment.get("id")
    evidence_data = (
        evidence_by_id.get(segment_id)
        if segment_id is not None else None
    ) or {}

    with st.container(border=True):
        st.markdown(
            f"### Segment {index + 1} "
            f"({segment['start']:.2f}s – {segment['end']:.2f}s)"
        )

        # Confidence and validation are deliberately separate.
        confidence_col, validation_col, review_col = st.columns(3)

        confidence = segment.get("confidence_score")
        confidence_col.metric(
            "Confidence",
            f"{confidence:.3f}" if isinstance(confidence, (int, float))
            else "Not available",
        )

        validation_status = segment.get("validation_status")
        validation_col.metric(
            "Validation status",
            str(validation_status) if validation_status is not None
            else "Not available",
        )

        review_col.write(
            f"**Reviewer status:** {segment.get('status', 'Unknown')}"
        )

        quality = segment.get("quality_score")
        st.write(
            f"**Audio quality:** {quality:.2f}"
            if isinstance(quality, (int, float))
            else "**Audio quality:** Not available"
        )

        if segment.get("flag_reason"):
            st.warning(segment["flag_reason"])

        # Conflict and evidence displayed side by side.
        conflict_col, evidence_col = st.columns(2)

        conflicts = evidence_data.get("conflicts", [])
        evidence = evidence_data.get("evidence", {})
        pass_source = evidence_data.get("pass_source")

        with conflict_col:
            st.markdown("**Conflicts**")
            if conflicts:
                st.json(conflicts)
            else:
                st.caption("No conflict data recorded.")

        with evidence_col:
            st.markdown("**Evidence**")
            if evidence:
                st.json(evidence)
            else:
                st.caption("No evidence data recorded.")

            if pass_source:
                st.caption(f"Pass source: {pass_source}")

        # Play the exact saved audio slice.
        audio_path = segment.get("audio_slice_path")

        if audio_path:
            audio_file = Path(audio_path)

            if not audio_file.is_absolute():
                audio_file = Path.cwd() / audio_file

            if audio_file.is_file():
                st.audio(str(audio_file), format="audio/wav")
            else:
                st.error(f"Audio slice not found: {audio_file}")
        else:
            st.warning("No saved audio slice is available.")

        corrected_text = st.text_area(
            "Transcript",
            value=segment.get("text") or "",
            key=f"text_{selected_lecture}_{index}",
            height=100,
        )

        review_statuses = [
            "pending",
            "needs_review",
            "accepted",
            "verified",
        ]

        current_status = segment.get("status", "pending")

        decision = st.selectbox(
            "Reviewer decision",
            review_statuses,
            index=(
                review_statuses.index(current_status)
                if current_status in review_statuses
                else 0
            ),
            key=f"status_{selected_lecture}_{index}",
        )

        if st.button(
            "Save review",
            key=f"save_{selected_lecture}_{index}",
        ):
            try:
                update_segment_review(
                    lecture_id=selected_lecture,
                    segment_index=index,
                    corrected_text=corrected_text,
                    status=decision,
                    flag_reason=segment.get("flag_reason"),
                    db_path=DB_PATH,
                )

                load_segments.clear()
                load_lectures.clear()

                st.success("Review saved to SQLite.")
                st.rerun()

            except Exception as error:
                st.error(f"Could not save review: {error}")
