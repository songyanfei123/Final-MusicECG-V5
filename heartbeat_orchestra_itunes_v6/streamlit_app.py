import streamlit as st
import pandas as pd

from music_api import search_tracks
from emotion_model import estimate_emotion_features
from ecg_visualizer import generate_ecg_art


def main() -> None:
    st.set_page_config(
        page_title="Heartbeat Orchestra",
        page_icon="❤️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Heartbeat Orchestra 🎵❤️")
    st.caption("Music-driven emotional ECG visualization using the iTunes Search API.")

    # Sidebar controls
    st.sidebar.subheader("1) Song Search (iTunes)")
    query = st.sidebar.text_input("Song title, artist, or both", value="Love wins all IU")

    country = st.sidebar.selectbox(
        "Country / Region",
        [
            "US",
            "CN",
            "KR",
            "JP",
            "GB",
            "DE",
            "FR",
            "AU",
            "BR",
            "CA",
        ],
        index=0,
    )

    if "search_results" not in st.session_state:
        st.session_state["search_results"] = []

    if st.sidebar.button("Search tracks", type="primary"):
        with st.spinner("Searching on iTunes..."):
            st.session_state["search_results"] = search_tracks(query, limit=8, country=country)

    results = st.session_state["search_results"]

    st.sidebar.subheader("2) Waveform Structure")
    peak_height = st.sidebar.slider(
        "Overall intensity (peak height)", 0.05, 3.0, 1.0, 0.05
    )
    heart_freq_scale = st.sidebar.slider(
        "Heartbeat frequency scale", 0.01, 2.0, 1.0, 0.01
    )

    st.sidebar.subheader("3) Artistic Style")
    color_theme = st.sidebar.selectbox(
        "Color theme",
        ["auto", "warm", "cool", "neon", "mono", "dreamy", "random"],
        index=0,
    )
    color_mode = st.sidebar.selectbox(
        "Color mode", ["solid", "gradient", "rainbow"], index=0
    )
    line_width = st.sidebar.slider("Line thickness", 1.0, 10.0, 3.0, 0.5)
    line_opacity = st.sidebar.slider("Line opacity", 0.2, 1.0, 0.9, 0.05)
    line_style = st.sidebar.selectbox(
        "Line style", ["solid", "dashed", "dotted", "dashdot"], index=0
    )
    glow_strength = st.sidebar.slider("Glow strength", 0.0, 1.0, 0.6, 0.05)

    background_style = st.sidebar.selectbox(
        "Background style",
        [
            "clean-minimal",
            "dreamy-soft",
            "starry-sky",
            "pastel-hearts",
        ],
        index=1,
    )

    st.sidebar.subheader("4) Data Mapping Strength")
    tempo_influence = st.sidebar.slider("Tempo influence", 0.0, 1.0, 1.0, 0.05)
    energy_influence = st.sidebar.slider("Energy influence", 0.0, 1.0, 1.0, 0.05)
    valence_influence = st.sidebar.slider("Valence influence", 0.0, 1.0, 1.0, 0.05)

    st.sidebar.subheader("5) Generation Control")
    duration_sec = st.sidebar.slider("Visualization duration (seconds)", 5, 20, 10, 1)
    seed = st.sidebar.slider("Random seed", 0, 9999, 42, 1)
    dpi = st.sidebar.selectbox("Resolution (DPI)", [100, 150, 200, 300], index=1)

    col_left, col_right = st.columns([2, 3])

    with col_left:
        st.markdown("### Track Selection & Info")
        if not results:
            st.info("Use the sidebar to search for a track on iTunes.")
            selected_track = None
            emotion = None
        else:
            options = [
                f"{t['track_name']} – {t['artist_name']} ({t.get('genre', 'Unknown genre')})"
                for t in results
            ]
            idx = st.selectbox(
                "Select a track",
                range(len(results)),
                format_func=lambda i: options[i],
            )
            selected_track = results[idx]
            emotion = estimate_emotion_features(selected_track)

            # Display song info card
            st.markdown("#### Track Information")
            info_cols = st.columns([1, 2])
            with info_cols[0]:
                if selected_track.get("artwork_url"):
                    url = selected_track["artwork_url"].replace("100x100", "300x300")
                    st.image(url, use_column_width=True)
            with info_cols[1]:
                st.markdown(f"**{selected_track.get('track_name', 'Unknown track')}**")
                st.write(selected_track.get("artist_name", ""))
                st.write(selected_track.get("album_name", ""))

                release_date = (selected_track.get("release_date") or "")[:10]
                if release_date:
                    st.write(f"Release: {release_date}")
                duration_ms = selected_track.get("track_time_ms") or 0
                if duration_ms:
                    minutes = int(duration_ms // 60000)
                    seconds = int((duration_ms % 60000) // 1000)
                    st.write(f"Duration: {minutes}:{seconds:02d}")
                genre = selected_track.get("genre")
                if genre:
                    st.write(f"Genre: {genre}")

            if emotion:
                st.markdown("#### Estimated Emotional Features")
                df = pd.DataFrame(emotion, index=["value"])
                st.dataframe(df, use_container_width=True)

    with col_right:
        st.markdown("### Emotional ECG Visualization")

        if results and emotion:
            bpm = float(emotion["tempo"]) * heart_freq_scale
            energy = float(emotion["energy"])
            valence = float(emotion["valence"])
            danceability = float(emotion["danceability"])

            if selected_track:
                title = selected_track.get("track_name", "Untitled")
                label_text = title[:40]
            else:
                label_text = None

            fig, png_bytes = generate_ecg_art(
                duration_sec=duration_sec,
                bpm=bpm,
                energy=energy,
                valence=valence,
                danceability=danceability,
                peak_height_scale=peak_height,
                color_theme=color_theme,
                color_mode=color_mode,
                line_width=line_width,
                line_opacity=line_opacity,
                line_style=line_style,
                glow_strength=glow_strength,
                tempo_influence=tempo_influence,
                energy_influence=energy_influence,
                valence_influence=valence_influence,
                seed=seed,
                dpi=dpi,
                background_style=background_style,
                annotate_text=label_text,
            )

            st.pyplot(fig, use_container_width=True)
            st.download_button(
                label="Download ECG as PNG",
                data=png_bytes,
                file_name="heartbeat_ecg_itunes_v6.png",
                mime="image/png",
            )
        else:
            st.info("Once you select a track, the emotional ECG visualization will appear here.")


if __name__ == "__main__":
    main()
