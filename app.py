"""Streamlit UI: upload an audio file, then chat with it.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from audio_rag.config import get_settings
from audio_rag.pipeline import build_default_pipeline

st.set_page_config(page_title="Audio RAG", page_icon="🎙️", layout="wide")
st.title("🎙️ Audio RAG — chat with your audio")
st.caption(
    "Speechmatics transcription → voyage-context-3 contextualized embeddings → "
    "MongoDB Atlas Vector Search → DeepSeek V3.2 via OpenRouter"
)


@st.cache_resource
def get_pipeline():
    return build_default_pipeline(get_settings())


if "messages" not in st.session_state:
    st.session_state.messages = []
if "audio_id" not in st.session_state:
    st.session_state.audio_id = None


with st.sidebar:
    st.header("1 — Index an audio file")
    uploaded = st.file_uploader(
        "Upload audio", type=["wav", "mp3", "m4a", "flac", "ogg", "aac"]
    )
    if uploaded and st.button("Transcribe & index", type="primary"):
        with st.status("Running ingestion pipeline...", expanded=True) as status:
            suffix = Path(uploaded.name).suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name

            st.write("Transcribing with Speechmatics (speaker diarization on)...")
            try:
                result = get_pipeline().ingest(tmp_path)
            except Exception as exc:  # surface config/API errors in the UI
                status.update(state="error")
                st.error(f"Ingestion failed: {exc}")
            else:
                st.session_state.audio_id = result.audio_id
                st.session_state.messages = []
                status.update(
                    label=(
                        f"Indexed {result.num_chunks} chunks "
                        f"from {result.num_turns} speaker turns."
                    ),
                    state="complete",
                )
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    if st.session_state.audio_id:
        st.success(f"Active audio: `{st.session_state.audio_id[:12]}…`")
    else:
        st.info("No audio indexed yet.")


st.header("2 — Ask questions")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask something about the audio..."):
    if not st.session_state.audio_id:
        st.warning("Index an audio file first (sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving + generating..."):
                answer = get_pipeline().ask(
                    question, audio_id=st.session_state.audio_id
                )
            st.markdown(answer.text)
            with st.expander("Retrieved context"):
                for ctx in answer.contexts:
                    st.markdown(
                        f"**{ctx.get('start', 0):.0f}s – {ctx.get('end', 0):.0f}s** "
                        f"(score {ctx.get('score', 0):.3f})\n\n> "
                        + ctx["text"].replace("\n", "\n> ")
                    )
        st.session_state.messages.append(
            {"role": "assistant", "content": answer.text}
        )
