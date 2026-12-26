import streamlit as st
import streamlit.components.v1 as components
import textwrap
import requests
import pandas as pd
import plotly.graph_objects as go
import psutil
from zoneinfo import ZoneInfo
from pathlib import Path
from datetime import datetime
import html
import re
import os
import sys
import json
import uuid

import base64

from dotenv import load_dotenv

IST = ZoneInfo("Asia/Kolkata")
# =========================================================
# STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Humanoid AI Assistant",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

USER_ID = "dineshwari"
SESSION_ID = "streamlit_main"



# =========================================================
# WEBCAM MODULE
# =========================================================

from api.webcam import render_live_webcam


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "messages": [],
    "last_prediction": None,
    "last_transcription": None,
    "voice_reply_audio": None,
    "voice_reply_text": None,
    "sensor_history": [],
    "last_sensor_update": None,
    "history_loaded": False,
    "last_vision_result": None,
    "task_hardware": None,
    "task_evaluation": None,
    "task_ai_answer": None,
    "task_description": None,
    "selected_page": "Dashboard",
    "recent_activity": [],
    "last_knowledge_result": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# NAVIGATION
# =========================================================

PAGES = [
    "Vision",
    "Audio",
    "Text Chat with Your AI Assistant",
    "Sensors",
    "Task Recommendations",
    "About"
]


def navigate_to(target):

    st.session_state.selected_page = target
    st.rerun()


def go_to_dashboard():

    st.session_state.selected_page = "Dashboard"
    st.rerun()


def add_activity(activity):

    now = datetime.now(IST).strftime("%I:%M:%S %p")

    st.session_state.recent_activity.insert(
        0,
        {
            "activity": activity,
            "time": now
        }
    )


def render_back_button():

    if st.button(
        "← Back to Dashboard",
        key="back_to_dashboard"
    ):

        go_to_dashboard()


# =========================================================
# REAL LAPTOP SENSOR FUNCTIONS
# =========================================================

def get_battery_data():

    try:

        battery = psutil.sensors_battery()

        if battery is None:

            return {
                "available": False,
                "percentage": None,
                "charging": None,
                "status": "Battery information unavailable"
            }

        percentage = round(battery.percent)
        charging = battery.power_plugged

        if charging:
            status = "Charging"

        elif percentage <= 10:
            status = "Low battery"

        else:
            status = "Discharging"

        return {
            "available": True,
            "percentage": percentage,
            "charging": charging,
            "status": status
        }

    except Exception:

        return {
            "available": False,
            "percentage": None,
            "charging": None,
            "status": "Battery information unavailable"
        }


def get_temperature_data():

    try:

        response = requests.get(
            "http://localhost:8085/data.json",
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        def find_cpu_temperature(node):

            if not isinstance(node, dict):
                return None

            if node.get("Text") == "Intel Core Ultra 5 125H":

                for category in node.get("Children", []):

                    if category.get("Text") == "Temperatures":

                        for sensor in category.get("Children", []):

                            if sensor.get("Text") == "CPU Package":

                                return float(
                                    sensor.get(
                                        "Value", ""
                                    ).replace("°C", "").strip()
                                )

            for child in node.get("Children", []):

                result = find_cpu_temperature(child)

                if result is not None:
                    return result

            return None

        temperature = find_cpu_temperature(data)

        if temperature is None:
            raise ValueError("CPU Package temperature sensor not found.")

        return {
            "available": True,
            "temperature": round(temperature, 1),
            "status": "Normal"
        }

    except Exception:

        return {
            "available": False,
            "temperature": None,
            "status": "Unavailable"
        }


# =========================================================
# TASK RECOMMENDATION HARDWARE CHECK
# =========================================================

def get_task_hardware_data():

    battery = psutil.sensors_battery()

    battery_percent = (
        round(battery.percent, 1)
        if battery else None
    )

    charging = (
        battery.power_plugged
        if battery else None
    )

    cpu_usage = psutil.cpu_percent(interval=1)

    memory = psutil.virtual_memory()

    ram_total = round(memory.total / (1024 ** 3), 2)
    ram_available = round(memory.available / (1024 ** 3), 2)
    ram_usage = memory.percent

    temperature_data = get_temperature_data()

    cpu_temperature = None

    if temperature_data and temperature_data.get("available"):
        cpu_temperature = temperature_data.get("temperature")

    return {
        "battery_percent": battery_percent,
        "charging": charging,
        "cpu_usage": cpu_usage,
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_available,
        "ram_usage": ram_usage,
        "cpu_temperature": cpu_temperature
    }


# =========================================================
# HARDWARE READINESS EVALUATION
# =========================================================

def evaluate_hardware(data):

    warnings = []
    critical = []

    battery = data["battery_percent"]
    charging = data["charging"]
    cpu = data["cpu_usage"]
    ram = data["ram_available_gb"]
    temperature = data["cpu_temperature"]

    if battery is not None:

        if battery <= 15 and not charging:
            warnings.append(
                "Battery is low. Connect the charger before starting."
            )

    if cpu >= 90:
        warnings.append(
            "CPU usage is already very high."
        )

    if ram < 2:
        critical.append(
            "Less than 2 GB of RAM is available."
        )

    elif ram < 4:
        warnings.append(
            "Available RAM is limited."
        )

    if temperature is not None:

        if temperature >= 95:
            critical.append(
                "CPU temperature is extremely high. Allow the laptop to cool."
            )

        elif temperature >= 85:
            warnings.append(
                "CPU temperature is high. Monitor temperatures carefully."
            )

    if critical:
        status = "Not Recommended"

    elif warnings:
        status = "Proceed with Caution"

    else:
        status = "Ready"

    return {
        "status": status,
        "warnings": warnings,
        "critical": critical
    }


# =========================================================
# SYSTEM HEALTH
# =========================================================

def calculate_system_health(battery_data, temperature_data):

    warnings = []
    critical = False

    battery = battery_data.get("percentage")
    temperature = temperature_data.get("temperature")

    if battery is not None:

        if battery <= 10:
            warnings.append("Battery critically low")
            critical = True

        elif battery <= 20:
            warnings.append("Battery level is low")

    if temperature is not None:

        if temperature >= 85:
            warnings.append("High CPU temperature")
            critical = True

        elif temperature >= 75:
            warnings.append("CPU temperature is elevated")

    if critical:

        return {
            "status": "Attention Required",
            "color": "#ff6d75",
            "warnings": warnings
        }

    if warnings:

        return {
            "status": "Warning",
            "color": "#f7b84b",
            "warnings": warnings
        }

    if (
        not battery_data.get("available")
        and not temperature_data.get("available")
    ):

        return {
            "status": "Limited Sensor Data",
            "color": "#f7b84b",
            "warnings": [
                "Laptop sensor information is unavailable"
            ]
        }

    return {
        "status": "Normal",
        "color": "#00d69b",
        "warnings": []
    }


# =========================================================
# SENSOR HISTORY
# =========================================================

def update_sensor_history(battery_data, temperature_data):

    now = datetime.now(IST)

    battery_value = battery_data.get("percentage")
    temperature_value = temperature_data.get("temperature")

    history = st.session_state.sensor_history

    record = {
        "Time": now,
        "Battery": battery_value,
        "Temperature": temperature_value
    }

    if history:

        last_record = history[-1]

        last_time = last_record["Time"]

        if (now - last_time).total_seconds() < 8:
            return

    history.append(record)

    if len(history) > 100:
        history.pop(0)

    st.session_state.last_sensor_update = now


# =========================================================
# SENSOR CLOCK
# =========================================================

def render_live_clock():

    clock_html = """
    <style>
        .clock-card {
            background: #101a2d;
            border: 1px solid #293955;
            border-radius: 12px;
            padding: 22px 18px;
            text-align: center;
            font-family: Arial, sans-serif;
            min-height: 105px;
            transition: all 0.25s ease;
            box-sizing: border-box;
        }

        .clock-card:hover {
            border-color: #168cff;
            box-shadow: 0 0 18px rgba(22, 140, 255, 0.25);
            transform: translateY(-3px);
            background: #152440;
        }

        .clock-label {
            color: #9fb0d0;
            font-size: 12px;
            margin-bottom: 10px;
            letter-spacing: 1px;
        }

        #live-clock {
            font-size: 30px;
            font-weight: 700;
            color: white;
        }

        #live-date {
            font-size: 13px;
            color: #9fb0d0;
            margin-top: 8px;
        }
    </style>

    <div class="clock-card">

        <div class="clock-label">
            LOCAL SYSTEM TIME
        </div>

        <div id="live-clock">
            Loading...
        </div>

        <div id="live-date"></div>

    </div>

    <script>
        function updateClock() {

            const now = new Date();

            document.getElementById("live-clock").innerText =
                now.toLocaleTimeString();

            document.getElementById("live-date").innerText =
                now.toLocaleDateString(undefined, {
                    weekday: "long",
                    year: "numeric",
                    month: "long",
                    day: "numeric"
                });
        }

        updateClock();

        setInterval(updateClock, 1000);
    </script>
    """

    components.html(
        clock_html,
        height=155
    )


# =========================================================
# SENSOR HISTORY GRAPH
# =========================================================

def render_sensor_history():

    history = st.session_state.sensor_history

    if not history:

        st.info("Waiting for sensor readings...")
        return

    history_df = pd.DataFrame(history)

    st.subheader("Sensor History")

    fig = go.Figure()

    if history_df["Battery"].notna().any():

        fig.add_trace(
            go.Scatter(
                x=history_df["Time"],
                y=history_df["Battery"],
                mode="lines+markers",
                name="Battery (%)",
                line=dict(width=3)
            )
        )

    if history_df["Temperature"].notna().any():

        fig.add_trace(
            go.Scatter(
                x=history_df["Time"],
                y=history_df["Temperature"],
                mode="lines+markers",
                name="CPU Temperature (°C)",
                line=dict(width=3)
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141d31",
        plot_bgcolor="#141d31",
        font_color="#ffffff",
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Time",
        yaxis_title="Reading",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# SENSOR MONITOR
# =========================================================

def render_sensor_monitor():

    battery_data = get_battery_data()
    temperature_data = get_temperature_data()

    health = calculate_system_health(
        battery_data,
        temperature_data
    )

    update_sensor_history(
        battery_data,
        temperature_data
    )

    st.title("System Sensor Monitor")

    st.write(
        "Live readings collected from your laptop's available hardware sensors."
    )

    render_live_clock()

    st.divider()

    battery_col, temperature_col = st.columns(2)

    with battery_col:

        st.markdown("### 🔋 Battery Status")

        if battery_data["available"]:

            percentage = battery_data["percentage"]

            st.metric(
                "Battery Percentage",
                f"{percentage}%"
            )

            if battery_data["charging"]:
                st.success("⚡ Laptop is charging")
            else:
                st.info("Laptop is running on battery")

            st.progress(percentage / 100)

            st.caption(battery_data["status"])

        else:

            st.warning(
                "Battery information is not available on this device."
            )

    with temperature_col:

        st.markdown("### 🌡️ CPU Temperature")

        if temperature_data["available"]:

            temperature = temperature_data["temperature"]

            st.metric(
                "CPU Temperature",
                f"{temperature} °C"
            )

            if temperature >= 85:
                st.error("High CPU temperature")

            elif temperature >= 75:
                st.warning("CPU temperature is elevated")

            else:
                st.success("Temperature is within the configured range")

        else:

            st.info(
                "CPU temperature is unavailable. "
                "Your operating system or hardware may not expose "
                "temperature sensor readings through psutil."
            )

    st.divider()

    st.subheader("System Health")

    with st.container(border=True):

        st.markdown(
            f"### ● {health['status']}"
        )

        st.caption(
            "Based on available battery and CPU temperature readings."
        )

    if health["warnings"]:

        for warning in health["warnings"]:
            st.warning(warning)

    elif health["status"] == "Normal":

        st.success("No sensor-related warnings detected.")

    st.divider()

    render_sensor_history()

    st.caption(
        "Readings refresh automatically every 10 seconds. "
        "Temperature readings depend on hardware and operating-system support."
    )


# =========================================================
# HTML RENDERING
# =========================================================

def render_html(content):

    st.html(textwrap.dedent(content))

@st.fragment(run_every="1s")
def render_dashboard_clock():

    now = datetime.now(IST)

    render_html(f"""
        <div class="dashboard-metric">

            <div class="metric-icon">🕒</div>

            <div class="metric-label">
                LOCAL TIME
            </div>

            <div class="metric-value">
                {now.strftime("%I:%M:%S %p")}
            </div>

            <div class="metric-caption">
                {now.strftime("%A, %d %B %Y")}
            </div>

        </div>
    """)
# =========================================================
# API FUNCTIONS
# =========================================================

def api_get(endpoint):

    try:

        response = requests.get(
            f"{API_URL}/{endpoint}",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


def api_post(endpoint, payload):

    try:

        response = requests.post(
            f"{API_URL}/{endpoint}",
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        st.error(f"Backend connection error: {e}")

        return None

# =========================================================
# SENTIMENT ANALYSIS
# =========================================================

def get_message_sentiment(text):

    try:

        response = requests.post(
            f"{API_URL}/sentiment",
            json={"text": text},
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        print("Sentiment analysis error:", error)
        return {
            "sentiment": "UNKNOWN",
            "indicator": "grey"
        }
def api_post_file(endpoint, uploaded_file, data):

    try:

        response = requests.post(
            f"{API_URL}/{endpoint}",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream"
                )
            },
            data=data,
            timeout=180
        )

        response.raise_for_status()

        return response.json()

    except requests.HTTPError:

        error_message = response.text

        try:
            error_message = response.json().get(
                "detail",
                error_message
            )

        except ValueError:
            pass

        st.error(f"Vision API error: {error_message}")

        return None

    except requests.RequestException as e:

        st.error(f"Backend connection error: {e}")

        return None


# =========================================================
# NVIDIA SPEECH TRANSCRIPTION
# =========================================================

def transcribe_audio(audio_file):

    nvidia_api_key = os.getenv("NVIDIA_API_KEY")

    if not nvidia_api_key:

        st.error(
            "NVIDIA_API_KEY was not found. Check that your project "
            ".env file contains NVIDIA_API_KEY=your_key."
        )

        return None

    transcription_url = (
        "https://1598d209-5e27-4d3c-8079-4751568b1081."
        "invocation.api.nvcf.nvidia.com/v1/audio/transcriptions"
    )

    headers = {
        "Authorization": f"Bearer {nvidia_api_key}"
    }

    files = {
        "file": (
            audio_file.name,
            audio_file.getvalue(),
            audio_file.type or "audio/wav"
        )
    }

    data = {
        "language": "en-US"
    }

    try:

        response = requests.post(
            transcription_url,
            headers=headers,
            files=files,
            data=data,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        transcript = result.get("text", "").strip()

        if not transcript:

            st.warning("No speech was detected in the recording.")
            return None

        return transcript

    except requests.HTTPError:

        try:

            error_detail = response.json().get(
                "detail",
                response.text
            )

        except ValueError:

            error_detail = response.text

        st.error(f"Speech recognition error: {error_detail}")

        return None

    except requests.RequestException as error:

        st.error(
            f"Could not connect to NVIDIA speech recognition: {error}"
        )

        return None

    except (ValueError, AttributeError) as error:

        st.error(
            f"Could not read the transcription response: {error}"
        )

        return None


# =========================================================
# SPEECH TEXT CLEANING
# =========================================================

def clean_text_for_speech(text):

    """Convert Markdown responses into natural, speakable text."""

    if not isinstance(text, str) or not text.strip():
        return ""

    text = html.unescape(text)

    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"```[\w+-]*\s*", "", text)
    text = text.replace("```", "").replace("`", "")

    lines = text.splitlines()

    processed_lines = []
    table_headers = None

    for line in lines:

        stripped = line.strip()

        if "|" in stripped:

            cells = [
                cell.strip()
                for cell in stripped.strip("|").split("|")
            ]

            if cells and all(
                re.fullmatch(
                    r":?-{3,}:?",
                    cell.replace(" ", "")
                )
                for cell in cells
            ):
                continue

            if table_headers is None:

                table_headers = cells
                continue

            spoken_cells = []

            for index, value in enumerate(cells):

                if not value:
                    continue

                if index < len(table_headers) and table_headers[index]:

                    spoken_cells.append(
                        f"{table_headers[index]}: {value}"
                    )

                else:

                    spoken_cells.append(value)

            if spoken_cells:
                processed_lines.append(". ".join(spoken_cells) + ".")

        else:

            table_headers = None
            processed_lines.append(line)

    text = "\n".join(processed_lines)

    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*>+\s?", "", text)
    text = re.sub(r"(?m)^\s*[-+*]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)

    text = re.sub(
        r"(?<!\w)(\*{1,3}|_{1,3})(?=\S)",
        "",
        text
    )

    text = re.sub(
        r"(?<=\S)(\*{1,3}|_{1,3})(?!\w)",
        "",
        text
    )

    text = text.replace("~~", "")

    text = re.sub(
        r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$",
        "",
        text
    )

    text = re.sub(
        r"(?<!\w)(?:([A-Za-z])\s+){3,}([A-Za-z])(?!\w)",
        lambda match: re.sub(r"\s+", "", match.group(0)),
        text
    )

    text = text.replace("\\\n", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# =========================================================
# SPLIT TEXT INTO CHUNKS
# =========================================================

def split_text_into_chunks(text, max_chars=400):

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = ""

    for sentence in sentences:

        words = sentence.split()

        for word in words:

            if len(word) > max_chars:

                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                for i in range(0, len(word), max_chars):
                    chunks.append(word[i:i + max_chars])

            elif len(current_chunk) + len(word) + 1 <= max_chars:

                current_chunk += (
                    (" " if current_chunk else "") + word
                )

            else:

                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = word

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# =========================================================
# NVIDIA TEXT-TO-SPEECH
# =========================================================

def synthesize_speech(text):

    if not isinstance(text, str) or not text.strip():
        return None

    nvidia_api_key = os.getenv("NVIDIA_API_KEY")

    if not nvidia_api_key:
        st.error("NVIDIA_API_KEY was not found in your project .env file.")
        return None

    tts_url = (
        "https://877104f7-e885-42b9-8de8-f6e4c6303969."
        "invocation.api.nvcf.nvidia.com/v1/audio/synthesize"
    )

    headers = {
        "Authorization": f"Bearer {nvidia_api_key}"
    }

    speech_text = clean_text_for_speech(text)

    speech_text = re.sub(
        r"\bproject\b",
        "PRAH-jekt",
        speech_text,
        flags=re.IGNORECASE
    )

    speech_text = re.sub(
        r"\bperfect\b",
        "PUR-fikt",
        speech_text,
        flags=re.IGNORECASE
    )

    if not speech_text:
        st.warning("There is no speakable text in the response.")
        return None

    chunks = split_text_into_chunks(speech_text, max_chars=400)

    audio_data_urls = []

    progress = st.progress(0)

    try:

        for index, chunk in enumerate(chunks):

            data = {
                "text": chunk,
                "language": "en-US",
                "voice": "Magpie-Multilingual.EN-US.Aria",
                "encoding": "LINEAR_PCM",
                "sample_rate_hz": "16000"
            }

            response = requests.post(
                tts_url,
                headers=headers,
                data=data,
                timeout=180
            )

            response.raise_for_status()

            audio_bytes = response.content

            if (
                not audio_bytes.startswith(b"RIFF")
                or b"WAVE" not in audio_bytes[:16]
            ):
                raise ValueError(
                    f"NVIDIA returned invalid WAV audio for chunk {index + 1}."
                )

            encoded_audio = base64.b64encode(
                audio_bytes
            ).decode("utf-8")

            audio_data_urls.append(
                f"data:audio/wav;base64,{encoded_audio}"
            )

            progress.progress((index + 1) / len(chunks))

        progress.empty()

        return audio_data_urls

    except requests.HTTPError:

        progress.empty()

        try:
            detail = response.json().get("detail", response.text)

        except (ValueError, AttributeError):
            detail = response.text

        st.error(f"Text-to-speech error: {detail}")

        return None

    except (requests.RequestException, ValueError) as error:

        progress.empty()

        st.error(f"Speech generation failed: {error}")

        return None
# =========================================================
# PLAY AUDIO CHUNKS SEQUENTIALLY
# =========================================================
def play_audio_chunks(audio_urls):

    if not audio_urls:
        return

    urls_json = json.dumps(audio_urls)

    player_html = f"""
    <div style="
        background:#141d31;
        border:1px solid #293955;
        border-radius:12px;
        padding:15px;
        font-family:Arial,sans-serif;
        color:white;
    ">

        <div id="audio-status"
             style="font-size:13px;margin-bottom:12px;color:#b4c4e1;">
            Ready to play
        </div>

        <button id="play-button"
            style="
                background:linear-gradient(100deg,#087dff,#5145ef);
                color:white;
                border:none;
                padding:11px 20px;
                border-radius:8px;
                font-weight:bold;
                cursor:pointer;
                width:100%;
            ">
            ▶ Play Response
        </button>

        <audio id="audio-player" preload="auto"></audio>

    </div>

    <script>

        const audioFiles = {urls_json};

        const player = document.getElementById("audio-player");
        const button = document.getElementById("play-button");
        const status = document.getElementById("audio-status");

        let currentIndex = 0;
        let playing = false;

        function playNext() {{

            if (currentIndex >= audioFiles.length) {{

                status.innerText = "✓ Complete response played";
                button.innerText = "↻ Play Again";
                button.disabled = false;
                playing = false;

                return;
            }}

            status.innerText =
                "Playing part " +
                (currentIndex + 1) +
                " of " +
                audioFiles.length;

            player.src = audioFiles[currentIndex];

            player.play().catch(error => {{

                status.innerText = "Playback error: " + error.message;
                button.disabled = false;
                button.innerText = "▶ Try Again";
                playing = false;

            }});
        }}

        player.addEventListener("ended", function() {{

            currentIndex++;
            playNext();

        }});

        player.addEventListener("error", function() {{

            status.innerText =
                "Could not load audio part " + (currentIndex + 1);

            button.disabled = false;
            button.innerText = "▶ Try Again";
            playing = false;

        }});

        button.addEventListener("click", function() {{

            if (playing) return;

            if (currentIndex >= audioFiles.length) {{
                currentIndex = 0;
            }}

            playing = true;
            button.disabled = true;
            button.innerText = "Playing...";

            playNext();

        }});

    </script>
    """

    components.html(player_html, height=120)

# =========================================================
# DELETE API
# =========================================================

def api_delete(endpoint):

    try:

        response = requests.delete(
            f"{API_URL}/{endpoint}",
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        st.error(f"Backend request error: {e}")

        return None


# =========================================================
# LOAD SAVED CHAT HISTORY
# =========================================================

if not st.session_state.history_loaded:

    saved_history = api_get(
        f"history/{SESSION_ID}"
    )

    if saved_history is not None:

        if isinstance(saved_history, dict):
            saved_messages = saved_history.get("messages", [])

        elif isinstance(saved_history, list):
            saved_messages = saved_history

        else:
            saved_messages = []

        if saved_messages and not st.session_state.messages:

            for saved_message in saved_messages:

                role = saved_message.get("role")
                content = saved_message.get("content")

                if role in ["user", "assistant"] and content:

                    st.session_state.messages.append({
                        "role": role,
                        "content": content
                    })

        st.session_state.history_loaded = True


# =========================================================
# CHAT FUNCTION
# =========================================================

def handle_chat_message(prompt, rerun=True):

    # Analyze user message sentiment
    sentiment_result = get_message_sentiment(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "sentiment": sentiment_result.get("sentiment", "UNKNOWN"),
        "indicator": sentiment_result.get("indicator", "grey")
    })

    with st.spinner("Nemotron is thinking..."):

        result = api_post(
            "process",
            {
                "command": prompt,
                "question": prompt,
                "user_id": USER_ID,
                "session_id": SESSION_ID
            }
        )

    if result:

        answer = (
            result.get("response")
            or result.get("knowledge_response")
            or "I couldn't generate a response."
        )

    else:

        answer = "I couldn't connect to the backend."

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    add_activity("Conversation completed")

    if rerun:
        st.rerun()

    return answer

# =========================================================
# SVG ROBOT ILLUSTRATION
# =========================================================

ROBOT = """
<svg viewBox="0 0 240 260"
    xmlns="http://www.w3.org/2000/svg">

<defs>

    <linearGradient id="body" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#ffffff"/>
        <stop offset="55%" stop-color="#c8d9f5"/>
        <stop offset="100%" stop-color="#718dbb"/>
    </linearGradient>

    <linearGradient id="face" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#172e54"/>
        <stop offset="100%" stop-color="#030c20"/>
    </linearGradient>

    <filter id="glow">
        <feGaussianBlur stdDeviation="5" result="blur"/>
        <feMerge>
            <feMergeNode in="blur"/>
            <feMergeNode in="SourceGraphic"/>
        </feMerge>
    </filter>

</defs>

<ellipse cx="120" cy="244" rx="72" ry="10"
        fill="#020a18" opacity=".5"/>

<path d="M55 235 Q55 175 120 175 Q185 175 185 235 Z"
     fill="url(#body)"
     stroke="#8cb5ed"
     stroke-width="3"/>

<path d="M82 185 Q120 205 158 185"
     fill="none"
     stroke="#789ac7"
     stroke-width="4"/>

<rect x="45" y="75" width="150" height="125" rx="48"
     fill="url(#body)"
     stroke="#9ab8e8"
     stroke-width="3"/>

<rect x="62" y="85" width="116" height="102" rx="37"
     fill="url(#face)"
     stroke="#345d91"
     stroke-width="3"/>

<rect x="34" y="110" width="20" height="55" rx="10"
     fill="#8db8f3"/>

<rect x="186" y="110" width="20" height="55" rx="10"
     fill="#8db8f3"/>

<circle cx="91" cy="130" r="11"
       fill="#00c8ff"
       filter="url(#glow)"/>

<circle cx="149" cy="130" r="11"
       fill="#00c8ff"
       filter="url(#glow)"/>

<path d="M103 155 Q120 169 137 155"
     stroke="#00c8ff"
     stroke-width="4"
     fill="none"
     stroke-linecap="round"/>

<rect x="96" y="55" width="48" height="18" rx="9"
     fill="#7eacf0"/>

<circle cx="120" cy="57" r="7"
       fill="#00c8ff"/>

<path d="M80 210 L70 250 M160 210 L170 250"
     stroke="#a9c6ef"
     stroke-width="12"
     stroke-linecap="round"/>

</svg>
"""


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080d19;
    --panel: #141d31;
    --panel-light: #1b2740;
    --border: #293955;
    --blue: #087bff;
    --cyan: #00caff;
    --green: #00d69b;
    --text: #f2f6ff;
    --muted: #a8b7d6;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1700px;
    padding: 3rem 2rem 2rem 2rem;
}

h1,h2,h3,p,label {
    font-family: 'Inter', sans-serif;
}

h1,h2,h3 {
    color: var(--text) !important;
}

/* GENERAL PANELS */

.panel {
    background: linear-gradient(145deg,#17233b,#111a2c);
    border: 1px solid #2b3b58;
    border-radius: 17px;
    padding: 19px;
    box-shadow: 0 8px 24px rgba(0,0,0,.18);
}

.panel-heading {
    font-size: 17px;
    font-weight: 700;
    color: #f4f7ff;
}

.panel-sub {
    color: #9fb0d0;
    font-size: 12px;
}

/* TOP BAR */

.topbar {
    background: linear-gradient(110deg,#121d33,#10182b);
    border: 1px solid #243653;
    border-radius: 16px;
    padding: 17px 22px;
    margin-bottom: 18px;
}

.connected {
    color: #00e6a3;
    font-weight: 600;
    font-size: 14px;
}

/* HERO */

.hero {
    min-height: 265px;
    border-radius: 22px;
    background:
        radial-gradient(circle at 15% 50%,#0875e9 0%,transparent 35%),
        radial-gradient(circle at 75% 40%,#063a83 0%,transparent 45%),
        linear-gradient(110deg,#092b61,#06152e 80%);
    border: 1px solid #1256a4;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    overflow: hidden;
    position: relative;
    padding: 22px;
    box-shadow: 0 12px 35px rgba(0,80,180,.12);
}

.hero:after {
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(#1c9aff 1px,transparent 1px);
    background-size: 35px 35px;
    opacity: .23;
    pointer-events: none;
}

.hero-robot {
    width: 34%;
    min-width: 220px;
    height: 220px;
    display: flex;
    justify-content: center;
    align-items: center;
    z-index: 1;
}

.hero-robot svg {
    height: 220px;
    width: 220px;
    filter: drop-shadow(0 0 18px #087bff);
}

.hero-text {
    z-index: 2;
    padding-left: 20px;
}

.hero-title {
    font-size: 32px;
    font-weight: 800;
    color: white;
    line-height: 1.3;
}

.hero-description {
    font-size: 15px;
    color: #c8ddff;
    margin-top: 12px;
    line-height: 1.8;
}

.badge {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 20px;
    border: 1px solid #00c987;
    color: #00edac;
    background: #064936;
    font-size: 12px;
    font-weight: 700;
}

/* DASHBOARD METRICS */

.dashboard-metric {
    min-height: 150px;
    border-radius: 18px;
    padding: 21px;
    box-sizing: border-box;

    background: linear-gradient(
    135deg,
    #10396d 0%,
    #092b61 55%,
    #071d3b 100%
);

    border: 1px solid #293955;
    overflow: hidden;
    position: relative;
    box-shadow: 0 8px 24px rgba(0,0,0,.18);
    transition: all .25s ease;
}

.dashboard-metric:hover {
    border-color: #168cff;
    transform: translateY(-3px);
    box-shadow: 0 0 20px rgba(8,125,255,.2);
}
/* EXACT HERO DOT PATTERN */
.dashboard-metric::after {
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(#1c9aff 1px,transparent 1px);
    background-size: 35px 35px;
    opacity: .23;
    pointer-events: none;
}

.dashboard-metric > * {
    position: relative;
    z-index: 1;
}

.dashboard-metric:hover {
    border-color: #168cff;
    transform: translateY(-3px);
    box-shadow: 0 0 20px rgba(8,125,255,.3);
}

.metric-icon {
    font-size: 27px;
}

.metric-label {
    color: #aebfdd;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-top: 13px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: white;
    margin-top: 7px;
}

.metric-caption {
    color: #8fa4c8;
    font-size: 11px;
    margin-top: 5px;
}
/* QUICK ACCESS CARDS ONLY */

/* Keep the welcome-banner gradient exclusive to dashboard feature cards */
div[data-testid="stButton"] button {
    min-height: 125px;
    height: 125px;
    width: 100%;
    box-sizing: border-box;
    border-radius: 16px;

    background:
    radial-gradient(rgba(28,154,255,.18) 1px,transparent 1px),
    linear-gradient(
        135deg,
        #10396d 0%,
        #092b61 55%,
        #071d3b 100%
    );

background-size: 35px 35px, auto;
background-position: 0 0, center;
background-repeat: repeat, no-repeat;

    border: 1px solid #1256a4;
    color: #f2f6ff;
    font-size: 14px;
    font-weight: 700;
    text-align: left;
    padding: 18px;
    transition: all .25s ease;
    white-space: pre-wrap;
}

div[data-testid="stButton"] button:hover {
    border: 1px solid #168cff;
    box-shadow: 0 0 20px rgba(8,125,255,.3);
    transform: translateY(-3px);
}

/* RECENT ACTIVITY */

.activity-scroll {
    height: 320px;
    overflow-y: auto;
    overflow-x: hidden;
    padding: 2px 8px 2px 2px;
}

.activity-scroll::-webkit-scrollbar {
    width: 6px;
}

.activity-scroll::-webkit-scrollbar-thumb {
    background: #294b78;
    border-radius: 10px;
}

.activity-scroll::-webkit-scrollbar-track {
    background: transparent;
}

.activity-item {
    background: #182640;
    border: 1px solid #293955;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 9px;
}

.activity-name {
    color: #edf3ff;
    font-size: 13px;
    font-weight: 600;
}

.activity-time {
    color: #8fa4c8;
    font-size: 11px;
    margin-top: 4px;
}

/* STATUS */

.status-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 0;
    border-bottom: 1px solid #293955;
    font-size: 13px;
}

.status-name {
    color: #c6d4ed;
}

.status-value {
    font-weight: 700;
}

/* OTHER COMPONENTS */

.bar {
    height: 10px;
    background: #293650;
    border-radius: 10px;
    overflow: hidden;
    margin-top: 8px;
}

.bar-fill {
    height: 100%;
    border-radius: 10px;
}

.sensor-row {
    margin-top: 18px;
}

.sensor-title {
    color: #eaf0ff;
    font-size: 13px;
}

.sensor-value {
    float: right;
    color: white;
    font-weight: 600;
}

.chat-user {
    background: linear-gradient(100deg,#1453bd,#3979ef);
    color: white;
    padding: 13px 17px;
    border-radius: 16px 16px 3px 16px;
    margin: 10px 0 10px 12%;
    font-size: 14px;
    overflow-wrap: anywhere;
}

.chat-bot {
    background: #25314a;
    color: #f2f6ff;
    padding: 13px 17px;
    border-radius: 16px 16px 16px 3px;
    margin: 10px 12% 10px 0;
    font-size: 14px;
    overflow-wrap: anywhere;
}

.recommendation {
    color: #e8efff;
    font-size: 14px;
    padding: 9px 0;
}

.stTextInput input,
.stTextArea textarea {
    background: #111c31;
    color: white;
    border: 1px solid #344866;
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background: #17233a;
    border: 1px solid #2c3d5b;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #2b3c59;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

@media(max-width: 700px) {

    .block-container {
        padding: 1rem;
    }

    .hero {
        flex-direction: column;
        text-align: center;
        padding: 15px;
    }

    .hero-robot {
        width: 100%;
        min-width: 0;
        height: 170px;
    }

    .hero-robot svg {
        height: 170px;
        width: 170px;
    }

    .hero-text {
        padding: 0 5px 20px;
    }

    .hero-title {
        font-size: 23px;
    }

    .hero-description {
        font-size: 14px;
    }

}
/* Reduce vertical spacing between dashboard rows */
div[data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}

/* Keep quick access cards compact */
div[data-testid="stHorizontalBlock"] {
    gap: 20px;
}
[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
}

[data-testid="stToolbar"] {
    display: none !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# BACKEND STATUS
# =========================================================

health = api_get("health")

backend_online = health is not None

if backend_online:

    connection_html = (
        '<span class="connected">● &nbsp; Backend Connected</span>'
    )

else:

    connection_html = (
        '<span style="color:#ff7373;font-weight:600;">'
        '● &nbsp; Backend Disconnected</span>'
    )

render_html(f"""
    <div class="topbar">

        <div style="display:flex;justify-content:space-between;
                    align-items:center;">

            <div>{connection_html}</div>

            <div style="color:#8fa4c8;font-size:12px;">
                HUMANOID AI ASSISTANT &nbsp; ◉
            </div>

        </div>

    </div>
""")


# =========================================================
# DASHBOARD
# =========================================================

page = st.session_state.selected_page

if page == "Dashboard":

    # -----------------------------------------------------
    # WELCOME BANNER
    # -----------------------------------------------------

    render_html(f"""
        <div class="hero">

            <div class="hero-robot">
                {ROBOT}
            </div>

            <div class="hero-text">

                <div class="badge">
                    ● AI SYSTEM {"ONLINE" if backend_online else "OFFLINE"}
                </div>

                <div class="hero-title" style="margin-top:15px;">
                    Hello! I'm your Humanoid AI Assistant.
                </div>

                <div class="hero-description">
                    Your intelligent simulation companion.<br>
                    Upload an image, speak, or ask me anything!
                </div>

            </div>

        </div>
    """)

    # -----------------------------------------------------
    # DASHBOARD DATA
    # -----------------------------------------------------

    battery_data = get_battery_data()

    battery_value = (
        f"{battery_data['percentage']}%"
        if battery_data["available"]
        else "N/A"
    )

    battery_caption = (
        battery_data["status"]
        if battery_data["available"]
        else "Battery information unavailable"
    )

    # -----------------------------------------------------
    # SYSTEM OVERVIEW
    # -----------------------------------------------------

    st.markdown("### System Overview")

    st.caption(
        "A quick overview of your assistant and device."
    )

    metric_cols = st.columns(3)

    with metric_cols[0]:

        render_html(f"""
            <div class="dashboard-metric">

                <div class="metric-icon">🤖</div>

                <div class="metric-label">
                    AI ASSISTANT
                </div>

                <div class="metric-value">
                    {"Online" if backend_online else "Offline"}
                </div>

                <div class="metric-caption">
                    Backend connection
                </div>

            </div>
        """)

    with metric_cols[1]:

        render_html(f"""
            <div class="dashboard-metric">

                <div class="metric-icon">🔋</div>

                <div class="metric-label">
                    BATTERY
                </div>

                <div class="metric-value">
                    {battery_value}
                </div>

                <div class="metric-caption">
                    {battery_caption}
                </div>

            </div>
        """)

    with metric_cols[2]:
        render_dashboard_clock()

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------
    # QUICK ACCESS
    # -----------------------------------------------------

    st.markdown("### Explore Your Assistant")

    st.caption(
        "Choose a feature to get started."
    )

    feature_data = [
        {
            "name": "Vision",
            "icon": "👁️",
            "description": "Image and camera understanding"
        },
        {
            "name": "Audio",
            "icon": "🎙️",
            "description": "Voice input and spoken responses"
        },
        {
            "name": "Text Chat with Your AI Assistant",
            "icon": "💬",
            "description": "Chat and explore robot knowledge"
        },
        {
            "name": "Sensors",
            "icon": "📡",
            "description": "Monitor laptop hardware readings"
        },
        {
            "name": "Task Recommendations",
            "icon": "⚙️",
            "description": "Evaluate tasks using hardware data"
        }
    ]

    # FIRST ROW: THREE CARDS

    row1 = st.columns(3)

    for column, feature in zip(row1, feature_data[:3]):

        with column:

            if st.button(
                f"{feature['icon']}  {feature['name']}\n\n{feature['description']}",
                key=f"dashboard_{feature['name']}",
                use_container_width=True
            ):

                navigate_to(feature["name"])

        st.markdown(
    "<div style='height:8px;'></div>",
    unsafe_allow_html=True
)

            # SECOND ROW: TWO FULL-WIDTH CARDS

    row2 = st.columns(2, gap="small")

    with row2[0]:
        feature = feature_data[3]

        if st.button(
            f"{feature['icon']}  {feature['name']}\n\n{feature['description']}",
            key=f"dashboard_{feature['name']}",
            use_container_width=True
        ):
            navigate_to(feature["name"])

    with row2[1]:
        feature = feature_data[4]

        if st.button(
            f"{feature['icon']}  {feature['name']}\n\n{feature['description']}",
            key=f"dashboard_{feature['name']}",
            use_container_width=True
        ):
            navigate_to(feature["name"])

    st.markdown(
    "<div style='height:8px;'></div>",
    unsafe_allow_html=True
)

    # -----------------------------------------------------
    # RECENT ACTIVITY AND SYSTEM STATUS
    # -----------------------------------------------------

    activity_col, status_col = st.columns(2, gap="small")
    with activity_col:

        st.markdown("### Recent Activity")

        activities = st.session_state.recent_activity

        with st.container(height=200, border=False):

            if activities:

                for item in activities:

                    st.markdown(
                        f"""
                        **◈ &nbsp; {html.escape(item['activity'])}**

                        {html.escape(item['time'])}

                     ---
                        """,
                        unsafe_allow_html=True
                    )

            else:

                st.markdown("No recent activity")
                st.caption("Your recent interactions will appear here.")

    with status_col:

        st.markdown("### System Status")

        battery_status = (
            "Available"
            if battery_data["available"]
            else "Unavailable"
        )

        voice_status = (
            "Configured"
            if os.getenv("NVIDIA_API_KEY")
            else "Not configured"
        )

        backend_color = (
            "#00d69b" if backend_online else "#ff6d75"
        )

        battery_color = (
            "#00d69b" if battery_data["available"] else "#f7b84b"
        )

        voice_color = (
            "#00d69b" if os.getenv("NVIDIA_API_KEY") else "#f7b84b"
        )

        statuses = [
            ("AI Backend", "Online" if backend_online else "Offline", backend_color),
            ("Battery Sensor", battery_status, battery_color),
            ("NVIDIA Voice API", voice_status, voice_color)
        ]

        for name, value, color in statuses:

            render_html(f"""
                <div class="status-item">

                    <span class="status-name">
                        {name}
                    </span>

                    <span class="status-value" style="color:{color};">
                        ● {value}
                    </span>

                </div>
            """)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "ℹ️ About This Project",
        use_container_width=True
    ):

        navigate_to("About")


# =========================================================
# VISION PAGE
# =========================================================

elif page == "Vision":

    render_back_button()

    st.title("Vision Recognition")

    st.write(
        "Use the same NVIDIA Nemotron vision model for live webcam "
        "analysis and uploaded image understanding."
    )

    st.subheader("Real-Time Camera Understanding")

    st.write(
        "The webcam captures frames periodically and sends them "
        "to the same vision API used for uploaded images."
    )

    st.info(
        "Live camera analysis uses NVIDIA Nemotron through your "
        "existing FastAPI vision endpoint. It does not use YOLO."
    )

    try:

        render_live_webcam()

    except Exception as error:

        st.error(
            f"Could not start the live webcam: {error}"
        )

    st.divider()

    st.subheader("Image Understanding")

    st.write(
        "Upload an image and ask Nemotron questions about the "
        "objects, icons and details it can see."
    )

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "webp"],
        key="vision_image_upload"
    )

    if uploaded_image is not None:

        image_col, question_col = st.columns([1, 1])

        with image_col:

            st.image(
                uploaded_image,
                caption=uploaded_image.name,
                use_container_width=True
            )

        with question_col:

            vision_question = st.text_area(
                "Ask a question about this image",
                value="Describe this image and identify all visible objects.",
                height=130,
                key="vision_question"
            )

            analyze_image = st.button(
                "Analyze Image",
                use_container_width=True,
                key="analyze_uploaded_image"
            )

            if analyze_image:

                if not vision_question.strip():

                    st.warning(
                        "Please enter a question about the image."
                    )

                else:

                    with st.spinner(
                        "Nemotron is examining your image..."
                    ):

                        vision_result = api_post_file(
                            "vision/analyze",
                            uploaded_image,
                            {
                                "question": vision_question.strip()
                            }
                        )

                    if vision_result:

                        st.session_state["last_vision_result"] = (
                            vision_result
                        )

                        add_activity("Image analyzed")

    else:

        st.info(
            "Upload an image to begin. Supported formats: PNG, JPG, "
            "JPEG and WEBP."
        )

    if st.session_state.get("last_vision_result"):

        vision_result = st.session_state["last_vision_result"]

        st.divider()

        st.subheader("Analysis Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.caption(
                f"Model: {vision_result.get('model', 'Unknown')}"
            )

        with result_col2:

            st.caption(
                f"Processing: {vision_result.get('device', 'Unknown')}"
            )

        st.markdown(
            vision_result.get(
                "analysis",
                "The model did not return an analysis."
            )
        )

        if st.button(
            "Clear Analysis",
            key="clear_vision_analysis"
        ):

            st.session_state["last_vision_result"] = None

            st.rerun()


# =========================================================
# AUDIO PAGE
# =========================================================

elif page == "Audio":

    render_back_button()

    st.title("Voice Assistant")

    st.write(
        "Have a voice conversation with the assistant. Record a message, "
        "and it will respond aloud."
    )

    st.subheader("🎙️ Voice Conversation")

    recorded_audio = st.audio_input(
        "Press the microphone button and speak",
        key="voice_recording"
    )

    if recorded_audio is not None:

        if st.button(
            "Send Message",
            type="primary",
            use_container_width=True,
            key="send_voice_message"
        ):

            with st.spinner("Transcribing your message..."):

                transcript = transcribe_audio(recorded_audio)

            if transcript:

                st.session_state.last_transcription = transcript

                st.markdown("**You said:**")

                st.info(transcript)

                answer = handle_chat_message(
                    transcript,
                    rerun=False
                )

                st.session_state.voice_reply_text = answer

                with st.spinner("Generating spoken response..."):

                    speech_audio = synthesize_speech(answer)

                st.session_state.voice_reply_audio = speech_audio

                if speech_audio:

                    add_activity("Voice message processed")

                    st.success(
                        "Voice response generated successfully."
                    )

    if st.session_state.voice_reply_text:

        st.divider()

        st.subheader("🤖 Assistant Response")

        st.write(st.session_state.voice_reply_text)

        if st.session_state.voice_reply_audio:

            play_audio_chunks(
                st.session_state.voice_reply_audio
            )

        else:

            st.warning(
                "A text response was generated, but speech generation failed. "
                "Check the NVIDIA TTS error above and your NVIDIA_API_KEY."
            )

    if st.button(
        "Start a New Voice Message",
        use_container_width=True
    ):

        st.session_state.last_transcription = None
        st.session_state.voice_reply_audio = None
        st.session_state.voice_reply_text = None

        st.rerun()

    st.caption(
        "Each recording is processed as a complete message. "
        "The assistant generates sequential audio using NVIDIA Magpie TTS. "
        "Continuous listening is not enabled."
    )


# =========================================================
# TEXT CHAT PAGE
# =========================================================

elif page == "Text Chat with Your AI Assistant":

    render_back_button()

    st.title("Chat with Your Assistant")

    st.caption("Powered by NVIDIA Nemotron")

    st.divider()

    # CHAT HEADER

    chat_col, clear_col = st.columns([4, 1])

    with chat_col:
        st.markdown("### Conversation")

    with clear_col:

        if st.button(
            "Clear Chat",
            use_container_width=True,
            key="clear_text_chat"
        ):

            clear_result = api_delete(
                f"history/{SESSION_ID}"
            )

            if clear_result is not None:

                st.session_state.messages = []
                st.rerun()

    # EMPTY CHAT STATE

    if not st.session_state.messages:

        render_html("""
            <div class="panel" style="
                text-align:center;
                padding:35px 20px;
                margin:15px 0;
            ">

                <div style="
                    font-size:34px;
                    margin-bottom:12px;
                ">
                    🤖
                </div>

                <div style="
                    font-size:20px;
                    font-weight:700;
                    color:#f2f6ff;
                ">
                    Start a conversation
                </div>

                <div style="
                    color:#9fb0d0;
                    font-size:14px;
                    margin-top:8px;
                ">
                    Ask me anything. I'm ready to help!
                </div>

            </div>
        """)

  # DISPLAY MESSAGES

    import html

    for index, message in enumerate(st.session_state.messages):

        with st.chat_message(message["role"]):

            if message["role"] == "user":

                indicator = message.get("indicator", "grey")

                colors = {
                "green": "#00d69b",
                "red": "#ff525e",
                "grey": "#a0a0a0"
                }

                light_color = colors.get(indicator, "#a0a0a0")
                message_text = html.escape(str(message["content"]))

                st.markdown(
                    f"""
                    <div style="
                    display:flex;
                    align-items:center;
                    gap:12px;
                    padding:2px 0;
                ">
                    <div style="
                        width:10px;
                        height:10px;
                        min-width:10px;
                        border-radius:50%;
                        background:{light_color};
                        box-shadow:0 0 6px {light_color};
                    "></div>
                    <div>{message_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.write(message["content"])
    # MESSAGE INPUT

    st.divider()

    with st.form("text_chat_form", clear_on_submit=True):

        input_col, button_col = st.columns([5, 1])

        with input_col:

            prompt = st.text_input(
                "Message",
                placeholder="Type your message here...",
                label_visibility="collapsed"
            )

        with button_col:

            submitted = st.form_submit_button(
                "Send",
                use_container_width=True
            )

        if submitted:

            if prompt.strip():
                handle_chat_message(prompt.strip())

            else:
                st.warning("Please enter a message.")
# =========================================================
# SENSOR PAGE
# =========================================================

elif page == "Sensors":

    render_back_button()

    @st.fragment(run_every="10s")
    def live_sensor_page():

        render_sensor_monitor()

    live_sensor_page()


# =========================================================
# TASK RECOMMENDATIONS PAGE
# =========================================================

elif page == "Task Recommendations":

    render_back_button()

    st.title("Task Recommendations")

    st.write(
        "Plan your next task and check whether your laptop "
        "has sufficient resources to handle it."
    )

    st.divider()

    task = st.text_area(
        "What are you planning to do?",
        placeholder=(
            "Example: I want to train a deep learning model "
            "using TensorFlow and Jupyter Notebook."
        ),
        height=120,
        key="task_recommendation_input"
    )

    analyze = st.button(
        "Analyze Task",
        use_container_width=True
    )

    if analyze:

        if not task.strip():

            st.warning("Please describe your planned task.")

        else:

            with st.spinner("Collecting hardware information..."):

                hardware = get_task_hardware_data()

            evaluation = evaluate_hardware(hardware)

            st.session_state["task_hardware"] = hardware
            st.session_state["task_evaluation"] = evaluation

            with st.spinner("Nemotron is analyzing your task..."):

                result = api_post(
                    "task-recommendations",
                    {
                        "task": task.strip(),
                        "hardware": hardware,
                        "evaluation": evaluation
                    }
                )

            if result:

                answer = (
                    result.get("analysis")
                    or "No recommendation was generated."
                )

                st.session_state["task_ai_answer"] = answer
                st.session_state["task_description"] = task.strip()

                add_activity("Task recommendation generated")

            else:

                st.session_state["task_ai_answer"] = (
                    "Unable to generate the AI task analysis. "
                    "Please check your backend."
                )

    hardware = st.session_state.get("task_hardware")
    evaluation = st.session_state.get("task_evaluation")

    if hardware and evaluation:

        st.divider()

        st.subheader("Hardware Overview")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "CPU Usage",
                f"{hardware['cpu_usage']}%"
            )

        with col2:

            st.metric(
                "RAM Usage",
                f"{hardware['ram_usage']}%"
            )

        with col3:

            if hardware["battery_percent"] is not None:

                st.metric(
                    "Battery",
                    f"{hardware['battery_percent']}%"
                )

            else:

                st.metric("Battery", "Unavailable")

        col4, col5, col6 = st.columns(3)

        with col4:

            st.metric(
                "Available RAM",
                f"{hardware['ram_available_gb']} GB"
            )

        with col5:

            if hardware["cpu_temperature"] is not None:

                st.metric(
                    "CPU Temperature",
                    f"{hardware['cpu_temperature']}°C"
                )

            else:

                st.metric(
                    "CPU Temperature",
                    "Unavailable"
                )

        with col6:

            st.metric(
                "Total RAM",
                f"{hardware['ram_total_gb']} GB"
            )

        st.divider()

        st.subheader("Task Readiness")

        status = evaluation["status"]

        if status == "Ready":

            st.success("READY")

        elif status == "Proceed with Caution":

            st.warning("PROCEED WITH CAUTION")

        else:

            st.error("NOT RECOMMENDED")

        for warning in evaluation["warnings"]:
            st.warning(warning)

        for issue in evaluation["critical"]:
            st.error(issue)

        st.divider()

        st.subheader("AI Task Analysis")

        st.write(
            st.session_state.get(
                "task_ai_answer",
                "AI analysis is unavailable."
            )
        )

        st.caption(
            "Recommendations are informational. "
            "They do not guarantee successful task execution."
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    render_back_button()

    st.title("About Humanoid AI")

    st.markdown("""
    ### An Intelligent Humanoid Assistant Prototype

    Humanoid AI is a simulation-based project that demonstrates
    how artificial intelligence can be used to build an interactive
    humanoid assistant.

    It brings together vision, voice, natural language understanding,
    and intelligent responses in one application.
    """)

    st.markdown("---")

    st.subheader("What Can It Do?")

    features = [
        ("Vision", "Understand webcam input and uploaded images."),
        ("Voice Interaction", "Accept voice input and respond with speech."),
        ("AI Conversations", "Understand natural language, answer questions, and retrieve relevant information."),
        ("Task Recommendations", "Evaluate simulated tasks and provide recommendations based on available system resources."),
        ("System Monitoring", "Monitor laptop battery, CPU temperature, and system health.")
    ]

    for i in range(0, len(features), 2):

        columns = st.columns(2, gap="medium")

        for column, (title, description) in zip(columns, features[i:i+2]):

            with column:

                with st.container(border=True):
                    st.markdown(f"#### {title}")
                    st.write(description)

    st.markdown("---")

    st.subheader("Note")

    st.info("""
    - This is a software-based simulation prototype, not a physical humanoid robot.
    - It does not control physical robot hardware or perform real-world robotic movements.
    - AI-generated responses and recommendations may not always be accurate.
    - System readings depend on the availability and accuracy of your device's sensors and monitoring tools.
    - Do not rely on this prototype for real-world safety-critical decisions.
    """)