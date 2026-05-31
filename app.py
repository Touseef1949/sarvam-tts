# streamlit_sarvam_tts.py

import os
import time
import uuid
from datetime import datetime
from typing import Dict, Optional, Tuple

import requests
import streamlit as st

# Page config — must be the first Streamlit command
st.set_page_config(
    page_title="Sarvam Text to Speech",
    page_icon="🔊",
    layout="wide",
)

# -----------------------------
# Config
# -----------------------------
API_URL = "https://api.sarvam.ai/text-to-speech/stream"

# You can extend this list based on available Sarvam speakers
VOICES = [
    {"id": "rahul", "name": "Rahul", "gender": "Male", "desc": "Composed voice that builds trust"},
    {"id": "kavya", "name": "Kavya", "gender": "Female", "desc": "Everyday conversational tone"},
    {"id": "ratan", "name": "Ratan", "gender": "Male", "desc": "Sharp articulation for clarity"},
    {"id": "priya", "name": "Priya", "gender": "Female", "desc": "Upbeat voice with personality"},
    {"id": "ishita", "name": "Ishita", "gender": "Female", "desc": "Polished voice for enterprise use"},
    {"id": "shreya", "name": "Shreya", "gender": "Female", "desc": "Precise pronunciation and enunciation"},
    {"id": "shruti", "name": "Shruti", "gender": "Female", "desc": "Natural and expressive delivery"},
]

LANGUAGE_OPTIONS = {
    "Hindi": "hi-IN",
    "English (India)": "en-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Bengali": "bn-IN",
    "Marathi": "mr-IN",
    "Gujarati": "gu-IN",
    "Punjabi": "pa-IN",
    "Urdu": "ur-IN",
}

QUALITY_OPTIONS = {
    "Standard (22.05 kHz)": 22050,
    "High (44.1 kHz)": 44100,
}

CODEC_MIME = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
}

DEFAULT_TEXT = """नमस्ते! Sarvam AI में आपका स्वागत है।

आप अपना text type कर सकते हैं या different voices को try करने के लिए किसी भी voice card पर play button पर click कर सकते हैं।
तो चलिए, अपनी भाषा में AI की ताकत experience करें!"""


# -----------------------------
# Helpers
# -----------------------------
def chunk_text(text: str, max_chars: int = 3500) -> list[str]:
    """
    Split text into chunks of at most `max_chars` length.
    Tries to split by newlines, then by sentence boundaries, then by spaces.
    """
    if len(text) <= max_chars:
        return [text]

    chunks = []
    current_chunk = ""
    
    # Simple split by paragraphs first
    paragraphs = text.split('\n')
    
    for para in paragraphs:
        if len(current_chunk) + len(para) + 1 <= max_chars:
            current_chunk += para + "\n"
        else:
            # Paragraph is too big for the current chunk.
            # If current_chunk has content, save it and start fresh
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                current_chunk = ""
                
            # If the paragraph itself is larger than max_chars, split by sentences
            if len(para) > max_chars:
                import re
                # Split by common sentence endings including Devanagari danda
                sentences = re.split(r'(?<=[.!?|।])\s+', para)
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 <= max_chars:
                        current_chunk += sentence + " "
                    else:
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                            current_chunk = ""
                            
                        # If a single sentence is STILL too large, split by spaces
                        if len(sentence) > max_chars:
                            words = sentence.split(' ')
                            for word in words:
                                if len(current_chunk) + len(word) + 1 <= max_chars:
                                    current_chunk += word + " "
                                else:
                                    if current_chunk.strip():
                                        chunks.append(current_chunk.strip())
                                    current_chunk = word + " "
                        else:
                            current_chunk = sentence + " "
            else:
                 current_chunk = para + "\n"
                 
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    return chunks

def init_state():
    if "generated_audio" not in st.session_state:
        # speaker_id -> {"bytes": b"...", "codec": "mp3", "filename": "...", "created_at": "..."}
        st.session_state.generated_audio: Dict[str, dict] = {}
    if "last_error" not in st.session_state:
        st.session_state.last_error = None


def build_payload(
    text: str,
    language_code: str,
    speaker: str,
    model: str,
    pace: float,
    sample_rate: int,
    codec: str,
    enable_preprocessing: bool,
) -> dict:
    return {
        "text": text,
        "target_language_code": language_code,
        "speaker": speaker,
        "model": model,
        "pace": pace,
        "speech_sample_rate": sample_rate,
        "output_audio_codec": codec,
        "enable_preprocessing": enable_preprocessing,
    }


def stream_tts_to_bytes(api_key: str, payload: dict) -> Tuple[bytes, str]:
    """
    Streams audio from Sarvam TTS API and returns (audio_bytes, codec)
    """
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }

    codec = payload.get("output_audio_codec", "mp3")

    # UI progress placeholders
    status = st.empty()
    progress = st.progress(0)

    received = 0
    chunks = []

    try:
        status.info("Connecting to TTS API...")

        with requests.post(
            API_URL,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(15, 300),  # connect timeout, read timeout
        ) as response:
            # If API returns non-200, show response text if possible
            if response.status_code >= 400:
                try:
                    err_text = response.text
                except Exception:
                    err_text = "Unable to read error response."
                raise requests.HTTPError(
                    f"HTTP {response.status_code}: {err_text}",
                    response=response,
                )

            status.info("Streaming audio...")
            # Content length may not be available for streamed responses
            total = response.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None

            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    chunks.append(chunk)
                    received += len(chunk)

                    # Progress behavior:
                    # - if total known: show real progress
                    # - else: animate pseudo progress capped at 95%, then complete at end
                    if total_bytes:
                        frac = min(received / total_bytes, 0.99)
                        progress.progress(int(frac * 100))
                        status.info(f"Received {received:,} / {total_bytes:,} bytes")
                    else:
                        # pseudo progress based on bytes received
                        pseudo = min(5 + (received // 20000), 95)
                        progress.progress(int(pseudo))
                        status.info(f"Received {received:,} bytes")

        audio_bytes = b"".join(chunks)
        progress.progress(100)
        status.success(f"Done! Received {len(audio_bytes):,} bytes.")
        time.sleep(0.2)
        status.empty()
        progress.empty()

        return audio_bytes, codec

    except Exception:
        progress.empty()
        status.empty()
        raise


def save_audio_locally(audio_bytes: bytes, codec: str, speaker_id: str) -> str:
    os.makedirs("generated_audio", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"generated_audio/{speaker_id}_{ts}_{uuid.uuid4().hex[:6]}.{codec}"
    with open(filename, "wb") as f:
        f.write(audio_bytes)
    return filename


def render_voice_card(
    voice: dict,
    current_config: dict,
    api_key: str,
    auto_save: bool,
):
    speaker_id = voice["id"]
    audio_record = st.session_state.generated_audio.get(speaker_id)

    with st.container(border=True):
        # 3-column layout inside each voice card to mimic "side-by-side" feel
        c1, c2, c3 = st.columns([2.3, 1.2, 2.5], vertical_alignment="center")

        with c1:
            st.markdown(f"**{voice['name']}**")
            tag = "🟦 Male" if voice["gender"].lower() == "male" else "🟪 Female"
            st.caption(f"{tag} • {voice['desc']}")

        with c2:
            btn_label = "Generate" if audio_record is None else "Regenerate"
            clicked = st.button(btn_label, key=f"gen_{speaker_id}", use_container_width=True)

        with c3:
            if audio_record:
                mime = CODEC_MIME.get(audio_record["codec"], "audio/mpeg")
                st.audio(audio_record["bytes"], format=mime)
                st.download_button(
                    "Download",
                    data=audio_record["bytes"],
                    file_name=audio_record["filename"].split("/")[-1],
                    mime=mime,
                    key=f"dl_{speaker_id}",
                    use_container_width=True,
                )
            else:
                st.caption("No preview yet. Click Generate.")

        if clicked:
            if not api_key.strip():
                st.error("Please enter your Sarvam API key in the sidebar.")
                return

            text = current_config["text"].strip()
            if not text:
                st.error("Please enter text to generate speech.")
                return

            text_chunks = chunk_text(text)
            
            try:
                all_audio_bytes = b""
                codec = current_config["output_audio_codec"]
                
                with st.spinner(f"Generating audio for {voice['name']} ({len(text_chunks)} chunks)..."):
                    for i, chunk in enumerate(text_chunks):
                        payload = build_payload(
                            text=chunk,
                            language_code=current_config["target_language_code"],
                            speaker=speaker_id,
                            model=current_config["model"],
                            pace=current_config["pace"],
                            sample_rate=current_config["speech_sample_rate"],
                            codec=codec,
                            enable_preprocessing=current_config["enable_preprocessing"],
                        )
                        audio_bytes, codec = stream_tts_to_bytes(api_key, payload)
                        all_audio_bytes += audio_bytes

                if auto_save:
                    saved_path = save_audio_locally(all_audio_bytes, codec, speaker_id)
                else:
                    saved_path = f"{speaker_id}.{codec}"

                st.session_state.generated_audio[speaker_id] = {
                    "bytes": all_audio_bytes,
                    "codec": codec,
                    "filename": saved_path,
                    "created_at": datetime.now().isoformat(),
                }
                st.success(f"{voice['name']} audio generated successfully.")
                st.rerun()

            except Exception as e:
                st.error(f"Failed to generate audio for {voice['name']}: {e}")


# -----------------------------
# App UI
# -----------------------------
def main():
    init_state()

    st.title("🔊 Sarvam Text-to-Speech (Streaming)")
    st.caption("Stream audio from Sarvam TTS API and preview multiple voices side by side.")

    # Sidebar
    with st.sidebar:
        st.header("Settings")

        # Try secrets first, then env var. Only show input as fallback.
        api_key = ""
        try:
            api_key = st.secrets["SARVAM_API_KEY"]
        except Exception:
            api_key = os.getenv("SARVAM_API_KEY", "")

        if not api_key:
            api_key = st.text_input(
                "Sarvam API Key",
                type="password",
                placeholder="sk-...",
                help="Paste your Sarvam API key. Get one at sarvam.ai",
            )

        st.markdown("---")
        auto_save = st.checkbox("Save generated audio locally", value=True)
        if st.button("Clear all generated previews", use_container_width=True):
            st.session_state.generated_audio = {}
            st.success("Cleared generated previews.")
            st.rerun()

        st.markdown("---")
        st.caption("API Endpoint")
        st.code(API_URL, language="text")

    # Main layout similar to screenshot
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    # LEFT PANEL (Text + Controls)
    with left_col:
        st.subheader("Text to Speech")
        text = st.text_area(
            "Input Text",
            value=DEFAULT_TEXT,
            height=260,
            placeholder="Type text here...",
            label_visibility="collapsed",
        )

        language_label = st.selectbox("Language", list(LANGUAGE_OPTIONS.keys()), index=0)
        target_language_code = LANGUAGE_OPTIONS[language_label]

        model = st.selectbox("Model", ["bulbul:v3"], index=0)

        quality_label = st.selectbox("Audio Quality", list(QUALITY_OPTIONS.keys()), index=0)
        speech_sample_rate = QUALITY_OPTIONS[quality_label]

        pace = st.slider("Speed", min_value=0.7, max_value=1.5, value=1.1, step=0.05)
        output_audio_codec = st.selectbox("Output Codec", ["mp3", "wav"], index=0)
        enable_preprocessing = st.checkbox("Enable Preprocessing", value=True)

        st.markdown("---")
        selected_speaker = st.selectbox(
            "Selected Speaker (for quick generate)",
            [v["id"] for v in VOICES],
            index=[v["id"] for v in VOICES].index("shreya") if "shreya" in [v["id"] for v in VOICES] else 0,
            format_func=lambda x: next((f"{v['name']} ({v['gender']})" for v in VOICES if v["id"] == x), x),
        )

        current_config = {
            "text": text,
            "target_language_code": target_language_code,
            "model": model,
            "pace": pace,
            "speech_sample_rate": speech_sample_rate,
            "output_audio_codec": output_audio_codec,
            "enable_preprocessing": enable_preprocessing,
        }

        action_col1, action_col2 = st.columns(2)
        with action_col1:
            generate_selected = st.button("Generate Selected Voice", use_container_width=True, type="primary")
        with action_col2:
            generate_all = st.button("Generate All Visible Voices", use_container_width=True)

        # Quick generate selected voice
        if generate_selected:
            if not api_key.strip():
                st.error("Please enter your Sarvam API key in the sidebar.")
            elif not text.strip():
                st.error("Please enter text to generate speech.")
            else:
                text_chunks = chunk_text(text)
                
                try:
                    all_audio_bytes = b""
                    codec = output_audio_codec
                    speaker_name = next((v["name"] for v in VOICES if v["id"] == selected_speaker), selected_speaker)
                    
                    with st.spinner(f"Generating {speaker_name} ({len(text_chunks)} chunks)..."):
                        for chunk in text_chunks:
                            payload = build_payload(
                                text=chunk,
                                language_code=target_language_code,
                                speaker=selected_speaker,
                                model=model,
                                pace=pace,
                                sample_rate=speech_sample_rate,
                                codec=codec,
                                enable_preprocessing=enable_preprocessing,
                            )
                            audio_bytes, codec = stream_tts_to_bytes(api_key, payload)
                            all_audio_bytes += audio_bytes

                    if auto_save:
                        saved_path = save_audio_locally(all_audio_bytes, codec, selected_speaker)
                    else:
                        saved_path = f"{selected_speaker}.{codec}"

                    st.session_state.generated_audio[selected_speaker] = {
                        "bytes": all_audio_bytes,
                        "codec": codec,
                        "filename": saved_path,
                        "created_at": datetime.now().isoformat(),
                    }
                    st.success(f"Generated audio for {speaker_name}.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error generating audio: {e}")

        # Generate all visible voices (careful: can take time/API quota)
        if generate_all:
            if not api_key.strip():
                st.error("Please enter your Sarvam API key in the sidebar.")
            elif not text.strip():
                st.error("Please enter text to generate speech.")
            else:
                text_chunks = chunk_text(text)
                total_voices = len(VOICES)
                prog = st.progress(0)
                msg = st.empty()

                for idx, voice in enumerate(VOICES, start=1):
                    msg.info(f"Generating {idx}/{total_voices}: {voice['name']} ({voice['id']}) - {len(text_chunks)} chunks")
                    try:
                        all_audio_bytes = b""
                        codec = output_audio_codec
                        
                        for chunk in text_chunks:
                            payload = build_payload(
                                text=chunk,
                                language_code=target_language_code,
                                speaker=voice["id"],
                                model=model,
                                pace=pace,
                                sample_rate=speech_sample_rate,
                                codec=codec,
                                enable_preprocessing=enable_preprocessing,
                            )
                            audio_bytes, codec = stream_tts_to_bytes(api_key, payload)
                            all_audio_bytes += audio_bytes

                        if auto_save:
                            saved_path = save_audio_locally(all_audio_bytes, codec, voice["id"])
                        else:
                            saved_path = f"{voice['id']}.{codec}"

                        st.session_state.generated_audio[voice["id"]] = {
                            "bytes": all_audio_bytes,
                            "codec": codec,
                            "filename": saved_path,
                            "created_at": datetime.now().isoformat(),
                        }
                    except Exception as e:
                        st.warning(f"Skipping {voice['name']} due to error: {e}")

                    prog.progress(int((idx / total_voices) * 100))

                msg.success("Finished generating available voice previews.")
                time.sleep(0.3)
                st.rerun()

        # Show selected voice preview at bottom
        selected_audio = st.session_state.generated_audio.get(selected_speaker)
        if selected_audio:
            st.markdown("### Selected Voice Preview")
            mime = CODEC_MIME.get(selected_audio["codec"], "audio/mpeg")
            st.audio(selected_audio["bytes"], format=mime)
            st.download_button(
                "Download Selected Audio",
                data=selected_audio["bytes"],
                file_name=selected_audio["filename"].split("/")[-1],
                mime=mime,
                use_container_width=True,
            )

    # RIGHT PANEL (Voice cards + inline players)
    with right_col:
        st.subheader("Voices")
        st.caption("Click Generate on any voice card to create and play that preview inline.")

        # Optional tabs like screenshot categories (UI only)
        tab1, tab2, tab3 = st.tabs(["Conversational", "Audiobooks", "Enterprise"])
        with tab1:
            for voice in VOICES:
                render_voice_card(
                    voice=voice,
                    current_config=current_config,
                    api_key=api_key,
                    auto_save=auto_save,
                )

        with tab2:
            st.info("You can reuse the same voices here or define a separate audiobook voice set.")
        with tab3:
            st.info("Enterprise presets can be added as another voice list with custom defaults.")

    # Footer notes
    st.markdown("---")
    st.caption(
        "Tip: Streamlit supports multiple inline audio players using `st.audio`. "
        "This gives a side-by-side preview UI similar to your screenshot layout."
    )

st.markdown("<p style='text-align:center; color:#888; font-size:0.85rem;'>🔊 Built by <a href='https://touseefshaik.com' target='_blank'>Touseef Shaik</a></p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()