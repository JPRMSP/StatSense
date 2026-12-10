
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage, fcluster

# --------------------------------------------------
# STAT SENSE - INDUSTRIAL FAULT CLASSIFICATION
# FI1941 - STATISTICAL PATTERN CLASSIFICATION
# --------------------------------------------------

st.set_page_config(
    page_title="StatSense - Fault Classification",
    page_icon="📊",
    layout="wide"
)

CLASSES = [
    "Normal",
    "Shaft Imbalance",
    "Shaft Misalignment",
    "Bearing Abnormality"
]

COLORS = {
    "Normal": "#16a34a",
    "Shaft Imbalance": "#eab308",
    "Shaft Misalignment": "#f97316",
    "Bearing Abnormality": "#dc2626"
}

FS = 128
N = 512
FEATURE_NAMES = [
    "RMS",
    "Standard Deviation",
    "Kurtosis",
    "Crest Factor",
    "Dominant Frequency",
    "Peak-to-Peak"
]

# --------------------------------------------------
# SIGNAL GENERATION
# --------------------------------------------------

def generate_signal(fault, noise=0.08):
    t = np.arange(N) / FS

    if fault == "Normal":
        signal = (
            0.20 * np.sin(2 * np.pi * 5 * t)
            + 0.05 * np.sin(2 * np.pi * 10 * t)
        )

    elif fault == "Shaft Imbalance":
        signal = (
            1.00 * np.sin(2 * np.pi * 5 * t)
        )

    elif fault == "Shaft Misalignment":
        signal = (
            0.65 * np.sin(2 * np.pi * 5 * t)
            + 0.45 * np.sin(2 * np.pi * 10 * t)
            + 0.15 * np.sin(2 * np.pi * 15 * t)
        )

    else:
        signal = 0.35 * np.sin(2 * np.pi * 5 * t)

        # Periodic bearing-impact pattern
        for center in np.arange(0.02, 4, 1 / 24):
            signal += 0.9 * np.exp(
                -((t - center) ** 2) / (2 * 0.003 ** 2)
            )

    signal += np.random.normal(0, noise, N)

    return t, signal


# --------------------------------------------------
# STATISTICAL FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(signal):
    mean = np.mean(signal)
    std = np.std(signal) + 1e-10

    rms = np.sqrt(np.mean(signal ** 2))
    kurtosis = np.mean(((signal - mean) / std) ** 4) - 3

    peak = np.max(np.abs(signal))
    crest_factor = peak / (rms + 1e-10)

    peak_to_peak = np.ptp(signal)

    frequencies = np.fft.rfftfreq(N, d=1 / FS)
    spectrum = np.abs(np.fft.rfft(signal))

    dominant_frequency = frequencies[
        np.argmax(spectrum[1:]) + 1
    ]

    return np.array([
        rms,
        std,
        kurtosis,
        crest_factor,
        dominant_frequency,
        peak_to_peak
    ])


# --------------------------------------------------
# MATHEMATICAL REFERENCE SIGNATURES
# --------------------------------------------------

def create_reference_signatures():
    references = {}

    for fault in CLASSES:
        _, signal = generate_signal(fault, noise=0.015)
        references[fault] = extract_features(signal)

    return references


REFERENCES = create_reference_signatures()

# Feature scales for distance and probability calculations.
SCALES = np.array([0.25, 0.25, 2.0, 1.0, 3.0, 0.6])

REFERENCE_MATRIX = np.array([
    REFERENCES[fault] for fault in CLASSES
])

# --------------------------------------------------
# BAYESIAN DECISION THEORY
# --------------------------------------------------

def bayesian_classifier(features):
    scores = {}

    for fault in CLASSES:
        difference = (
            features - REFERENCES[fault]
        ) / SCALES

        # Gaussian log likelihood, diagonal covariance
        log_likelihood = -0.5 * np.sum(difference ** 2)

        # Equal prior probabilities
        log_prior = np.log(1 / len(CLASSES))

        scores[fault] = log_likelihood + log_prior

    values = np.array(list(scores.values()))
    values -= np.max(values)

    probabilities = np.exp(values)
    probabilities /= np.sum(probabilities)

    result = dict(zip(CLASSES, probabilities))

    prediction = max(result, key=result.get)

    return prediction, result


# --------------------------------------------------
# K NEAREST NEIGHBOUR
# --------------------------------------------------

def knn_classifier(features, k=3):
    distances = np.sqrt(
        np.sum(
            ((REFERENCE_MATRIX - features) / SCALES) ** 2,
            axis=1
        )
    )

    nearest = np.argsort(distances)[:k]

    votes = {fault: 0 for fault in CLASSES}

    for index in nearest:
        votes[CLASSES[index]] += 1

    prediction = max(votes, key=votes.get)

    return prediction, distances


# --------------------------------------------------
# PARZEN WINDOW ESTIMATION
# --------------------------------------------------

def parzen_classifier(features, bandwidth=1.0):
    densities = {}

    for fault in CLASSES:
        difference = (
            features - REFERENCES[fault]
        ) / SCALES

        distance_squared = np.sum(difference ** 2)

        densities[fault] = np.exp(
            -distance_squared / (2 * bandwidth ** 2)
        )

    prediction = max(densities, key=densities.get)

    return prediction, densities


# --------------------------------------------------
# LINEAR DISCRIMINANT FUNCTION
# --------------------------------------------------

def linear_discriminant(features):
    normalized = (
        features - REFERENCES["Normal"]
    ) / SCALES

    scores = {}

    for fault in CLASSES:
        centroid = (
            REFERENCES[fault] - REFERENCES["Normal"]
        ) / SCALES

        # Linear discriminant score
        scores[fault] = (
            np.dot(normalized, centroid)
            - 0.5 * np.dot(centroid, centroid)
        )

    prediction = max(scores, key=scores.get)

    return prediction, scores


# --------------------------------------------------
# SESSION INITIALIZATION
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "current" not in st.session_state:
    st.session_state.current = None

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("StatSense - Industrial Fault Classification")
st.caption(
    "FI1941 | Statistical Pattern Classification | "
    "Real-Time Statistical Sensor Intelligence"
)

st.info(
    "Live mathematical vibration simulation using "
    "Bayesian decision theory, KNN, Parzen estimation "
    "and linear discriminant functions. "
    "No external datasets or pretrained models."
)

# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------

st.sidebar.header("Sensor Configuration")

selected_fault = st.sidebar.selectbox(
    "Select operating condition to simulate",
    CLASSES
)

noise_level = st.sidebar.slider(
    "Sensor noise level",
    0.0,
    0.35,
    0.08,
    0.01
)

auto_run = st.sidebar.checkbox(
    "Enable continuous simulation",
    value=False,
    key="auto_run"
)

if st.sidebar.button("Clear observation history"):
    st.session_state.history = []
    st.session_state.current = None
    st.rerun()

st.sidebar.divider()

st.sidebar.write("**Signal Configuration**")
st.sidebar.write(f"Sampling frequency: {FS} Hz")
st.sidebar.write(f"Samples per observation: {N}")
st.sidebar.write("Window duration: 4 seconds")

# --------------------------------------------------
# LIVE ACQUISITION
# --------------------------------------------------

def acquire_observation():
    t, signal = generate_signal(
        selected_fault,
        noise_level
    )

    features = extract_features(signal)

    bayes_prediction, probabilities = bayesian_classifier(
        features
    )

    knn_prediction, distances = knn_classifier(features)

    parzen_prediction, densities = parzen_classifier(
        features
    )

    linear_prediction, linear_scores = linear_discriminant(
        features
    )

    observation = {
        "signal": signal,
        "time": t,
        "features": features,
        "actual": selected_fault,
        "prediction": bayes_prediction,
        "probabilities": probabilities,
        "knn": knn_prediction,
        "parzen": parzen_prediction,
        "linear": linear_prediction,
        "distances": distances
    }

    st.session_state.current = observation

    st.session_state.history.append({
        "features": features.copy(),
        "prediction": bayes_prediction,
        "actual": selected_fault
    })

    st.session_state.history = (
        st.session_state.history[-100:]
    )


# --------------------------------------------------
# CONTINUOUS ACQUISITION PANEL
# --------------------------------------------------

@st.fragment(run_every="1s")
def live_acquisition():
    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button(
            "Acquire Sensor Reading",
            type="primary",
            use_container_width=True
        ):
            acquire_observation()

        if auto_run:
            acquire_observation()
            st.caption("Continuous simulation is running.")
        else:
            st.caption("Manual acquisition mode.")

    with col2:
        st.write(
            "Selected simulation condition: "
            f"**{selected_fault}**"
        )

        st.write(
            "Each acquisition produces a new signal "
            "and statistical classification."
        )


live_acquisition()

# --------------------------------------------------
# CURRENT RESULT
# --------------------------------------------------

observation = st.session_state.current

if observation is None:
    st.warning(
        "Acquire a sensor reading to start statistical "
        "pattern classification."
    )
    st.stop()

prediction = observation["prediction"]
probabilities = observation["probabilities"]

st.divider()
st.subheader("Live Classification Result")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Bayesian Classification",
    prediction
)

c2.metric(
    "Confidence",
    f"{probabilities[prediction] * 100:.2f}%"
)

c3.metric(
    "KNN Result",
    observation["knn"]
)

c4.metric(
    "Parzen Result",
    observation["parzen"]
)

st.write(
    "Classification is based on the mathematical "
    "reference signatures and the selected Gaussian "
    "decision assumptions."
)

# --------------------------------------------------
# SIGNAL VISUALIZATION
# --------------------------------------------------

st.divider()
st.subheader("1. Real-Time Vibration Signal")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=observation["time"],
        y=observation["signal"],
        mode="lines",
        name="Vibration Signal",
        line=dict(color="#2563eb", width=1.5)
    )
)

fig.update_layout(
    xaxis_title="Time (seconds)",
    yaxis_title="Amplitude",
    height=350,
    margin=dict(l=20, r=20, t=20, b=20)
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

st.divider()
st.subheader("2. Statistical Feature Extraction")

feature_cols = st.columns(3)

for i, name in enumerate(FEATURE_NAMES):
    feature_cols[i % 3].metric(
        name,
        f"{observation['features'][i]:.4f}"
    )

# --------------------------------------------------
# BAYESIAN PROBABILITIES
# --------------------------------------------------

st.divider()
st.subheader("3. Bayesian Decision Theory")

bayes_fig = go.Figure(
    go.Bar(
        x=list(probabilities.keys()),
        y=[
            value * 100
            for value in probabilities.values()
        ],
        marker_color=[
            COLORS[name] for name in probabilities
        ]
    )
)

bayes_fig.update_layout(
    xaxis_title="Operating Condition",
    yaxis_title="Posterior Probability (%)",
    height=350
)

st.plotly_chart(
    bayes_fig,
    use_container_width=True
)

st.write(
    "**Decision rule:** Select the class with the "
    "highest posterior probability under equal priors "
    "and the specified Gaussian feature assumptions."
)

# --------------------------------------------------
# ALGORITHM COMPARISON
# --------------------------------------------------

st.divider()
st.subheader("4. Classification Algorithm Comparison")

comparison = {
    "Bayesian Decision": observation["prediction"],
    "K-Nearest Neighbour": observation["knn"],
    "Parzen Window": observation["parzen"],
    "Linear Discriminant": observation["linear"]
}

for algorithm, result in comparison.items():
    st.write(f"**{algorithm}:** {result}")

# --------------------------------------------------
# FEATURE TABLE
# --------------------------------------------------

st.divider()
st.subheader("5. Reference Signature Comparison")

st.write(
    "Compare the current observation against "
    "the four mathematical reference signatures."
)

import pandas as pd

reference_table = []

for fault in CLASSES:
    row = {"Operating Condition": fault}

    for i, name in enumerate(FEATURE_NAMES):
        row[name] = round(
            REFERENCES[fault][i], 4
        )

    reference_table.append(row)

st.dataframe(
    pd.DataFrame(reference_table),
    use_container_width=True,
    hide_index=True
)

# --------------------------------------------------
# UNIT V - HIERARCHICAL CLUSTERING
# --------------------------------------------------

st.divider()
st.subheader("6. Unsupervised Hierarchical Clustering")

history = st.session_state.history

if len(history) >= 4:

    feature_matrix = np.array([
        item["features"] for item in history
    ])

    normalized_matrix = (
        feature_matrix - REFERENCES["Normal"]
    ) / SCALES

    tree = linkage(
        normalized_matrix,
        method="ward"
    )

    cluster_labels = fcluster(
        tree,
        t=4,
        criterion="maxclust"
    )

    cluster_data = []

    for i, item in enumerate(history):
        cluster_data.append({
            "Observation": i + 1,
            "Cluster": int(cluster_labels[i]),
            "Bayesian Classification": item["prediction"]
        })

    st.write(
        "Hierarchical clustering groups recent "
        "observations according to feature similarity."
    )

    st.dataframe(
        pd.DataFrame(cluster_data),
        use_container_width=True,
        hide_index=True
    )

    cluster_fig = go.Figure()

    cluster_fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(cluster_labels) + 1),
            y=cluster_labels,
            mode="markers+lines",
            marker=dict(
                color=cluster_labels,
                colorscale="Viridis",
                size=10
            ),
            name="Cluster"
        )
    )

    cluster_fig.update_layout(
        xaxis_title="Observation Number",
        yaxis_title="Cluster Number",
        height=300
    )

    st.plotly_chart(
        cluster_fig,
        use_container_width=True
    )

else:
    st.info(
        "Acquire at least four observations to "
        "perform hierarchical clustering."
    )

# --------------------------------------------------
# SYSTEM SUMMARY
# --------------------------------------------------

st.divider()
st.subheader("7. System Summary")

total = len(history)

if total:
    correct = sum(
        item["prediction"] == item["actual"]
        for item in history
    )

    accuracy = 100 * correct / total

    a, b, c = st.columns(3)

    a.metric("Total Observations", total)
    b.metric("Correct Classifications", correct)
    c.metric("Observed Agreement", f"{accuracy:.2f}%")

    st.caption(
        "Observed agreement is calculated against the "
        "selected simulation condition. It is not a "
        "validated real-world machine accuracy."
    )

st.divider()
