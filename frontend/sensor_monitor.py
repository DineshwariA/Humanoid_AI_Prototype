import streamlit as st
import psutil
import pandas as pd
import plotly.graph_objects as go

from datetime import datetime


# =========================================================
# SENSOR DATA COLLECTION
# =========================================================

def get_battery_data():

    battery = psutil.sensors_battery()

    if battery is None:

        return {
            "available": False,
            "percentage": None,
            "charging": None
        }

    return {
        "available": True,
        "percentage": round(battery.percent),
        "charging": battery.power_plugged
    }


def get_temperature_data():

    try:

        temperatures = psutil.sensors_temperatures()

        readings = []

        for sensor_group in temperatures.values():

            for sensor in sensor_group:

                if sensor.current is not None:

                    readings.append(sensor.current)

        if readings:

            return {
                "available": True,
                "temperature": round(max(readings), 1)
            }

    except (AttributeError, OSError):

        pass

    return {
        "available": False,
        "temperature": None
    }


# =========================================================
# SYSTEM HEALTH
# =========================================================

def calculate_system_health(battery, temperature):

    if not battery["available"]:

        return "Unknown", "Battery information unavailable"

    percentage = battery["percentage"]

    if percentage <= 10:

        return "Critical", "Battery level is critically low"

    if percentage <= 20:

        return "Warning", "Battery level is low"

    if temperature["available"]:

        temp = temperature["temperature"]

        if temp >= 85:

            return "Critical", "High CPU temperature"

        if temp >= 75:

            return "Warning", "CPU temperature is elevated"

    return "Normal", "System operating normally"


# =========================================================
# LIVE CLOCK
# =========================================================

def render_clock():

    clock_html = """
    <div style="
        background:linear-gradient(120deg,#17233b,#111a2c);
        border:1px solid #293955;
        border-radius:15px;
        padding:20px;
        text-align:center;
    ">

        <div style="
            color:#9fb0d0;
            font-size:13px;
            margin-bottom:8px;
        ">
            LOCAL SYSTEM TIME
        </div>

        <div id="live-clock" style="
            color:white;
            font-size:35px;
            font-weight:800;
            letter-spacing:2px;
        ">
            --:--:--
        </div>

        <div id="live-date" style="
            color:#a8b7d6;
            font-size:13px;
            margin-top:8px;
        ">
        </div>

    </div>

    <script>

        function updateClock() {

            const now = new Date();

            document.getElementById("live-clock").innerText =
                now.toLocaleTimeString("en-IN", {
                    hour12: true
                });

            document.getElementById("live-date").innerText =
                now.toLocaleDateString("en-IN", {
                    weekday: "long",
                    day: "numeric",
                    month: "long",
                    year: "numeric"
                });
        }

        updateClock();

        setInterval(updateClock, 1000);

    </script>
    """

    st.components.v1.html(
        clock_html,
        height=135
    )


# =========================================================
# SENSOR HISTORY
# =========================================================

def update_history(battery, temperature):

    if "sensor_history" not in st.session_state:

        st.session_state.sensor_history = []

    record = {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Battery": battery["percentage"],
        "Temperature": temperature["temperature"]
    }

    st.session_state.sensor_history.append(record)

    st.session_state.sensor_history = (
        st.session_state.sensor_history[-100:]
    )


# =========================================================
# SENSOR HISTORY GRAPH
# =========================================================

def render_history():

    history = st.session_state.sensor_history

    if not history:

        st.info("Waiting for sensor readings...")

        return

    df = pd.DataFrame(history)

    st.subheader("Sensor History")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["Time"],
            y=df["Battery"],
            mode="lines+markers",
            name="Battery (%)",
            connectgaps=False
        )
    )

    if df["Temperature"].notna().any():

        fig.add_trace(
            go.Scatter(
                x=df["Time"],
                y=df["Temperature"],
                mode="lines+markers",
                name="CPU Temperature (°C)",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141d31",
        plot_bgcolor="#141d31",
        font_color="#ffffff",
        height=370,
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20
        ),
        xaxis_title="Time",
        yaxis_title="Reading",
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# MAIN SENSOR PAGE
# =========================================================

@st.fragment(run_every="10s")
def render_sensor_monitor():

    battery = get_battery_data()

    temperature = get_temperature_data()

    health, health_message = calculate_system_health(
        battery,
        temperature
    )

    update_history(
        battery,
        temperature
    )

    st.title("System Monitoring")

    st.caption(
        "Live monitoring using available laptop system information."
    )

    st.divider()

    # -----------------------------------------------------
    # BATTERY
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🔋 Battery")

        if battery["available"]:

            st.metric(
                "Battery Level",
                f"{battery['percentage']}%"
            )

            if battery["charging"]:

                st.success("⚡ Connected to power")

            else:

                st.info("Running on battery")

            st.progress(
                battery["percentage"] / 100
            )

        else:

            st.warning(
                "Battery information is unavailable. "
                "Your device may not have a battery."
            )

    # -----------------------------------------------------
    # TEMPERATURE
    # -----------------------------------------------------

    with col2:

        st.markdown("### 🌡️ CPU Temperature")

        if temperature["available"]:

            st.metric(
                "Current Temperature",
                f"{temperature['temperature']} °C"
            )

            st.caption(
                "Reading obtained from the available system sensors."
            )

        else:

            st.metric(
                "Current Temperature",
                "Unavailable"
            )

            st.caption(
                "This device does not expose CPU temperature "
                "through the available system interface."
            )

    st.divider()

    # -----------------------------------------------------
    # SYSTEM HEALTH
    # -----------------------------------------------------

    st.subheader("System Health")

    if health == "Normal":

        st.success(
            f"🟢 {health} — {health_message}"
        )

    elif health == "Warning":

        st.warning(
            f"🟡 {health} — {health_message}"
        )

    elif health == "Critical":

        st.error(
            f"🔴 {health} — {health_message}"
        )

    else:

        st.info(
            f"⚪ {health} — {health_message}"
        )

    st.divider()

    # -----------------------------------------------------
    # LIVE CLOCK
    # -----------------------------------------------------

    st.subheader("Local Time")

    render_clock()

    st.divider()

    # -----------------------------------------------------
    # SENSOR HISTORY
    # -----------------------------------------------------

    render_history()

    st.caption(
        f"Last sensor refresh: {datetime.now().strftime('%d %b %Y, %H:%M:%S')}"
    )

    st.caption(
        "Battery and temperature readings are refreshed approximately "
        "every 10 seconds. The clock updates every second."
    )