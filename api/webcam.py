import streamlit as st
import streamlit.components.v1 as components
import requests
import os
import av
import cv2
import time
import threading
import textwrap

from datetime import datetime
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)
VISION_ENDPOINT = f"{API_URL}/vision/analyze"

FRAME_INTERVAL = 4
REQUEST_TIMEOUT = 45


# --------------------------------------------------
# RESPONSE FORMATTER
# --------------------------------------------------

def format_vision_result(data):

    if not isinstance(data, dict):
        return str(data)

    # Nemotron-style image analysis response
    if data.get("analysis"):
        return str(data["analysis"])

    if data.get("description"):
        return str(data["description"])

    if data.get("answer"):
        return str(data["answer"])

    # Detection-style response
    detected_objects = data.get("detected_objects")

    if detected_objects:
        if isinstance(detected_objects, list):
            return "Detected objects: " + ", ".join(
                str(item) for item in detected_objects
            )

        return str(detected_objects)

    detections = data.get("detections")

    if detections:
        names = []

        for item in detections:
            if isinstance(item, dict):
                name = item.get("object", "Unknown")
                names.append(str(name))

        if names:
            return "Detected objects: " + ", ".join(names)

    return data.get("message", "No description returned.")


# --------------------------------------------------
# LIVE WEBCAM PROCESSOR
# --------------------------------------------------

class LiveVisionProcessor(VideoProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_frame_id = 0
        self.processed_frame_id = -1

        self.latest_analysis = "Waiting for camera..."
        self.latest_error = None

        self.running = True

        self.worker = threading.Thread(
            target=self.process_frames,
            daemon=True
        )

        self.worker.start()

    # ----------------------------------------------
    # RECEIVE WEBCAM FRAME
    # ----------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        with self.lock:

            self.latest_frame = image.copy()
            self.latest_frame_id += 1

            display_text = self.latest_analysis

        # Display a short analysis preview on the video
        preview = textwrap.shorten(
            display_text.replace("\n", " "),
            width=75,
            placeholder="..."
        )

        cv2.rectangle(
            image,
            (0, 0),
            (image.shape[1], 65),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            image,
            preview,
            (12, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    # ----------------------------------------------
    # SEND FRAMES TO EXISTING VISION API
    # ----------------------------------------------

    def process_frames(self):

        while self.running:

            time.sleep(FRAME_INTERVAL)

            with self.lock:

                if self.latest_frame is None:
                    continue

                if self.latest_frame_id == self.processed_frame_id:
                    continue

                frame = self.latest_frame.copy()
                frame_id = self.latest_frame_id

                self.processed_frame_id = frame_id

            try:

                success, encoded_image = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 85]
                )

                if not success:
                    continue

                image_bytes = encoded_image.tobytes()

                files = {
                    "file": (
                        "webcam_frame.jpg",
                        image_bytes,
                        "image/jpeg"
                    )
                }

                response = requests.post(
                    VISION_ENDPOINT,
                    files=files,
                    timeout=REQUEST_TIMEOUT
                )

                response.raise_for_status()

                result = response.json()

                analysis = format_vision_result(result)

                with self.lock:

                    self.latest_analysis = analysis
                    self.latest_error = None

            except requests.exceptions.Timeout:

                with self.lock:
                    self.latest_error = "Vision API request timed out."

            except requests.exceptions.ConnectionError:

                with self.lock:
                    self.latest_error = (
                        "Cannot connect to the vision API. "
                        "Make sure FastAPI is running."
                    )

            except Exception as error:

                with self.lock:
                    self.latest_error = str(error)

    # ----------------------------------------------
    # GET LATEST ANALYSIS
    # ----------------------------------------------

    def get_analysis(self):

        with self.lock:

            return {
                "analysis": self.latest_analysis,
                "error": self.latest_error
            }

    # ----------------------------------------------
    # STOP PROCESSOR
    # ----------------------------------------------

    def stop(self):

        self.running = False


# --------------------------------------------------
# DISPLAY LIVE WEBCAM
# --------------------------------------------------

def render_live_webcam():

    st.subheader("Live Camera Vision")

    st.write(
        "The camera captures frames periodically and sends "
        "them to the same vision model used for image uploads."
    )

    context = webrtc_streamer(
        key="nemotron_live_webcam",
        video_processor_factory=LiveVisionProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.markdown("---")

    st.subheader("Live AI Analysis")

    if context.video_processor:

        processor = context.video_processor

        # Refresh this section every two seconds
        _display_live_analysis(processor)

    else:

        st.info("Start the camera to begin AI analysis.")


# --------------------------------------------------
# AUTO-REFRESH ANALYSIS DISPLAY
# --------------------------------------------------

@st.fragment(run_every=2)
def _display_live_analysis(processor):

    result = processor.get_analysis()

    if result["error"]:

        st.error(result["error"])

    else:

        st.success("Vision model connected")

        st.write(result["analysis"])