"""CortexVeil interactive audit dashboard for on-device EEG sanitization and .ncc consent."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import OUTPUTS_DIR, REPORTS_DIR
from src.dashboard_backend import (
    CHANNEL_GROUPS,
    MI_2_NAMES,
    MI_4_NAMES,
    DashboardEngine,
    FirewallMode,
    SubjectBatch,
)
from src.ncc import NCCError, RevocationRegistry, export_bids_sanitized_recording
from src.preprocess import CANONICAL_CHANNELS

st.set_page_config(
    page_title="CortexVeil - EEG Privacy Firewall",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
header[data-testid="stHeader"] {
    height: 1.9rem !important;
    min-height: 1.9rem !important;
    background: transparent !important;
}
div[data-testid="stSidebarHeader"] {
    height: 1.75rem !important;
    min-height: 1.75rem !important;
    margin-bottom: 0.1rem !important;
    padding: 0.15rem 0.5rem 0 0.5rem !important;
}
div[data-testid="stSidebarContent"] {
    scrollbar-gutter: auto !important;
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
}
div[data-testid="stSidebarUserContent"] {
    padding-top: 0 !important;
    padding-bottom: 0.4rem !important;
}
section[data-testid="stSidebar"] .stVerticalBlock > :not(:last-child) {
    margin-bottom: 0.36rem !important;
}
section[data-testid="stSidebar"] .stHeading h2,
section[data-testid="stSidebar"] .stHeading h3 {
    margin: 0.15rem 0 0 0 !important;
    padding: 0 !important;
    font-size: 1.02rem !important;
    line-height: 1.25 !important;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stMain"] [data-testid="stWidgetLabel"] {
    min-height: 0 !important;
    margin-bottom: 0.12rem !important;
}
section[data-testid="stMain"] div[data-testid="stMainBlockContainer"],
div[data-testid="stMainBlockContainer"].block-container {
    padding-top: 0.6rem !important;
    padding-bottom: 0.5rem !important;
    padding-left: 1.4rem !important;
    padding-right: 1.4rem !important;
    max-width: 100% !important;
}
section[data-testid="stMain"] .stVerticalBlock > :not(:last-child) {
    margin-bottom: 0.45rem !important;
}
.cv-header {
    display: flex;
    align-items: baseline;
    gap: 0.85rem;
    flex-wrap: wrap;
    padding-bottom: 0.15rem;
    border-bottom: 1px solid rgba(128, 128, 128, 0.18);
}
.cv-brand {
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.cv-sub {
    font-size: 0.84rem;
    opacity: 0.72;
}
.status-line {
    padding: 0.45rem 0.85rem;
    border-radius: 6px;
    font-size: 0.86rem;
    font-weight: 500;
    margin: 0.1rem 0;
    border: 1px solid rgba(128, 128, 128, 0.22);
}
.status-active {
    background: rgba(16, 185, 129, 0.10);
    border-left: 4px solid #10b981;
}
.status-bypass {
    background: rgba(245, 158, 11, 0.12);
    border-left: 4px solid #f59e0b;
}
.status-blocked {
    background: rgba(239, 68, 68, 0.12);
    border-left: 4px solid #ef4444;
}
.cv-posthoc-strip {
    font-size: 0.80rem;
    padding: 0.3rem 0.75rem;
    border-radius: 5px;
    background: rgba(128, 128, 128, 0.05);
    border: 1px solid rgba(128, 128, 128, 0.16);
}
div[data-testid="stMetric"] {
    background: rgba(128, 128, 128, 0.04);
    border: 1px solid rgba(128, 128, 128, 0.16);
    padding: 0.45rem 0.7rem;
    border-radius: 6px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 1.25rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DOWNSTREAM_APP_PRESETS: dict[str, tuple[str, bool]] = {
    "AAC Cursor App (motor_imagery:left_right)": ("motor_imagery:left_right", False),
    "4-Class BCI Wheelchair (motor_imagery:4class)": ("motor_imagery:4class", False),
    "Rogue Biometric Profiler (biometric_reidentification)": ("biometric_reidentification", False),
    "Affective Ad Tracker (emotion_inference)": ("emotion_inference", False),
    "Raw EEG Harvester (allow_raw_eeg check)": ("motor_imagery:left_right", True),
}

AAC_COMMAND_MAP = {
    "Left Fist": "Cursor Move Left",
    "Right Fist": "Cursor Move Right",
    "Both Fists": "Confirm / Select",
    "Both Feet": "Scroll / Next Page",
}


@st.cache_resource(show_spinner="Loading EEGNet models, ONNX sessions, and dataset store...")
def get_engine() -> DashboardEngine:
    return DashboardEngine()


def _init_session_state() -> None:
    if "crl_path" not in st.session_state:
        st.session_state.crl_path = OUTPUTS_DIR / "dashboard_session" / "crl.json"
        st.session_state.crl_path.parent.mkdir(parents=True, exist_ok=True)
        if st.session_state.crl_path.exists():
            st.session_state.crl_path.unlink()
    if "crl" not in st.session_state:
        st.session_state.crl = RevocationRegistry(st.session_state.crl_path)
    if "consent_state" not in st.session_state:
        st.session_state.consent_state = None
    if "consent_key_tag" not in st.session_state:
        st.session_state.consent_key_tag = None
    if "window_idx" not in st.session_state:
        st.session_state.window_idx = 1
    if "bids_export_res" not in st.session_state:
        st.session_state.bids_export_res = None
    if "permitted_tasks" not in st.session_state:
        st.session_state.permitted_tasks = ["motor_imagery:left_right", "motor_imagery:4class"]


def _ensure_consent(
    engine: DashboardEngine,
    subject_label: str,
    firewall_mode: FirewallMode,
    permitted_tasks: list[str],
    force_reissue: bool = False,
    expired: bool = False,
) -> dict:
    tag = (subject_label, firewall_mode, tuple(permitted_tasks))
    if (
        force_reissue
        or st.session_state.consent_state is None
        or st.session_state.consent_key_tag != tag
    ):
        st.session_state.consent_state = engine.issue_session_consent(
            subject_label=subject_label,
            firewall_mode=firewall_mode,
            permitted_tasks=permitted_tasks,
            ttl_seconds=3600,
            expires_immediately=expired,
        )
        st.session_state.consent_key_tag = tag
        st.session_state.crl = RevocationRegistry(st.session_state.crl_path)
        if st.session_state.crl_path.exists():
            st.session_state.crl_path.unlink()
    return st.session_state.consent_state


def _plot_attacker_top5(res: dict, true_subj_label: str | None) -> go.Figure:
    rows = res["top5_subjects"]
    subjects = [r["subject"] for r in rows][::-1]
    probs = [r["prob"] * 100.0 for r in rows][::-1]
    colors = [
        "#ef4444" if (true_subj_label and s == true_subj_label) else "#64748b"
        for s in subjects
    ]
    fig = go.Figure(
        go.Bar(
            x=probs,
            y=subjects,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(
        x=100.0 / 109.0,
        line_dash="dash",
        line_color="#10b981",
        annotation_text="Chance (0.92%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=dict(text="Subject-ID Attacker (109 Classes) - Top-5", font=dict(size=13), y=0.96, yanchor="top"),
        xaxis_title="Probability (%)",
        xaxis_range=[0, 114],
        height=235,
        margin=dict(l=15, r=25, t=34, b=34),
    )
    return fig


def _plot_mi_probs(res: dict, true_event: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="MI-2 (L vs R)",
            x=[f"2C: {n}" for n in MI_2_NAMES],
            y=[p * 100.0 for p in res["mi2_probs"]],
            marker_color=["#38bdf8", "#0284c7"],
            text=[f"{p * 100:.1f}%" for p in res["mi2_probs"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="MI-4 (4-Class)",
            x=[f"4C: {n}" for n in MI_4_NAMES],
            y=[p * 100.0 for p in res["mi4_probs"]],
            marker_color=["#34d399", "#10b981", "#a78bfa", "#8b5cf6"],
            text=[f"{p * 100:.1f}%" for p in res["mi4_probs"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text=f"Motor-Imagery Decoders (Truth: {true_event})", font=dict(size=13), y=0.96, yanchor="top"),
        yaxis_title="Confidence (%)",
        yaxis_range=[0, 118],
        barmode="group",
        height=235,
        margin=dict(l=15, r=15, t=34, b=54),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5, font=dict(size=11)),
    )
    return fig


def _plot_epoch_timeline(timeline: list[dict[str, Any]], current_idx: int) -> go.Figure:
    xs = [row["window"] for row in timeline]
    id_colors = ["#ef4444" if row["id_leaked"] else "#10b981" for row in timeline]
    id_text = [
        f"Window {row['window']} (Run {row['run']} - {row['event']}) | Pred: {row['id_pred']} | "
        + ("LEAKED" if row["id_leaked"] else "BLOCKED")
        for row in timeline
    ]

    mi_colors = []
    mi_text = []
    for row in timeline:
        if row["mi_correct"] is True:
            mi_colors.append("#0284c7")
            mi_text.append(f"Window {row['window']} ({row['event']}): MI Correct")
        elif row["mi_correct"] is False:
            mi_colors.append("#f59e0b")
            mi_text.append(f"Window {row['window']} ({row['event']}): MI Missed")
        else:
            mi_colors.append("#cbd5e1")
            mi_text.append(f"Window {row['window']} ({row['event']}): Rest")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=[1.0] * len(xs),
            mode="markers",
            marker=dict(symbol="square", size=12, color=id_colors),
            text=id_text,
            hoverinfo="text",
            name="Identity Protection",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=[0.0] * len(xs),
            mode="markers",
            marker=dict(symbol="circle", size=11, color=mi_colors),
            text=mi_text,
            hoverinfo="text",
            name="MI Command",
            showlegend=False,
        )
    )
    fig.add_vline(x=current_idx, line_width=2, line_color="#475569")
    fig.update_layout(
        title=dict(
            text="Epoch Run Audit (Top: Subject ID Red=Leaked, Green=Blocked | Bottom: MI Blue=Correct, Amber=Missed)",
            font=dict(size=12),
            y=0.95,
            yanchor="top",
        ),
        yaxis=dict(
            tickvals=[0.0, 1.0],
            ticktext=["MI Command", "Subject ID"],
            range=[-0.55, 1.55],
            zeroline=False,
        ),
        xaxis_title="Window Index (4.0 s epochs)",
        height=128,
        margin=dict(l=74, r=15, t=28, b=26),
    )
    return fig


def _plot_waveforms(
    raw_win: np.ndarray,
    out_win: np.ndarray,
    firewall_on: bool,
    group_name: str,
) -> go.Figure:
    t = np.arange(raw_win.shape[1]) / 160.0
    fig = go.Figure()
    ch_names = CHANNEL_GROUPS[group_name]
    for k, ch_name in enumerate(ch_names):
        ch_idx = CANONICAL_CHANNELS.index(ch_name)
        offset = k * 4.0
        fig.add_trace(
            go.Scatter(
                x=t,
                y=raw_win[ch_idx] + offset,
                mode="lines",
                name=f"{ch_name} Raw",
                line=dict(color="rgba(100,116,139,0.55)", width=1.2),
            )
        )
        if firewall_on:
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=out_win[ch_idx] + offset,
                    mode="lines",
                    name=f"{ch_name} Sanitized",
                    line=dict(color="#10b981", width=1.5),
                )
            )
    fig.update_layout(
        title=dict(text=f"EEG Trace - {group_name} (4.0 s @ 160 Hz)", font=dict(size=13), y=0.96, yanchor="top"),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude + Offset",
        height=265,
        margin=dict(l=15, r=15, t=34, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.36, xanchor="center", x=0.5, font=dict(size=10)),
    )
    return fig


def _plot_psd(res: dict, firewall_on: bool) -> go.Figure:
    freqs = res["psd_freqs"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=res["psd_raw_db"],
            mode="lines",
            name="Raw PSD (1-50 Hz)",
            line=dict(color="#f59e0b", width=2),
        )
    )
    if firewall_on:
        fig.add_trace(
            go.Scatter(
                x=freqs,
                y=res["psd_out_db"],
                mode="lines",
                name="Sanitized PSD (ONNX)",
                line=dict(color="#10b981", width=2.2),
            )
        )
    fig.add_vrect(
        x0=31.0,
        x1=50.0,
        fillcolor="rgba(239,68,68,0.10)",
        layer="below",
        line_width=0,
        annotation_text="31-50 Hz Gamma/EMG",
        annotation_position="bottom right",
    )
    fig.add_vrect(
        x0=7.5,
        x1=13.5,
        fillcolor="rgba(168,85,247,0.08)",
        layer="below",
        line_width=0,
        annotation_text="7.5-13.5 Hz IAPF",
        annotation_position="bottom left",
    )
    fig.update_layout(
        title=dict(text="Welch Power Spectral Density (64-Channel Mean)", font=dict(size=13), y=0.96, yanchor="top"),
        xaxis_title="Frequency (Hz)",
        xaxis_range=[1, 50],
        yaxis_title="Power (dB)",
        height=265,
        margin=dict(l=15, r=15, t=34, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.36, xanchor="center", x=0.5, font=dict(size=11)),
    )
    return fig


def _render_cohort_tab(engine: DashboardEngine) -> None:
    ev = engine.cohort_summary
    base = engine.baseline_summary.get("benchmarks", {})
    if not ev or not base:
        st.info("Cohort evaluation JSON files not found under outputs/reports/.")
        return

    frz = ev["frozen_models_on_sanitized"]
    adp = ev["adaptive_models_on_sanitized"]
    onnx_b = ev["onnx_benchmark"]

    c_l, c_r = st.columns(2)
    with c_l:
        labels = [
            "Subject-ID (109)",
            "MI-2 (L vs R)",
            "MI-4 (4-Class)",
        ]
        fig_cohort = go.Figure()
        fig_cohort.add_trace(
            go.Bar(
                name="Raw Baseline",
                x=labels,
                y=[
                    base["subject_id_all_to_mi"]["test_top1_acc"] * 100.0,
                    base["mi_2class_run_disjoint"]["test_top1_acc"] * 100.0,
                    base["mi_4class_run_disjoint"]["test_top1_acc"] * 100.0,
                ],
                marker_color="#f59e0b",
            )
        )
        fig_cohort.add_trace(
            go.Bar(
                name="INT8 ONNX (Frozen)",
                x=labels,
                y=[
                    frz["onnx_int8"]["subject_id_all_to_mi"]["top1_acc"] * 100.0,
                    frz["onnx_int8"]["mi_2class_run_disjoint"]["top1_acc"] * 100.0,
                    frz["onnx_int8"]["mi_4class_run_disjoint"]["top1_acc"] * 100.0,
                ],
                marker_color="#10b981",
            )
        )
        fig_cohort.add_trace(
            go.Bar(
                name="30-Epoch Post-Hoc Auditor / Adapted",
                x=labels,
                y=[
                    adp["adaptive_subject_id_all_to_mi"]["test_top1_acc"] * 100.0,
                    adp["adapted_mi_2class_run_disjoint"]["test_top1_acc"] * 100.0,
                    adp["adapted_mi_4class_run_disjoint"]["test_top1_acc"] * 100.0,
                ],
                marker_color="#38bdf8",
            )
        )
        fig_cohort.update_layout(
            title="109-Subject Cohort: Privacy Collapse vs. Task Retention",
            yaxis_title="Test Accuracy (%)",
            yaxis_range=[0, 108],
            barmode="group",
            height=310,
            margin=dict(l=20, r=20, t=42, b=72),
            legend=dict(orientation="h", yanchor="top", y=-0.36, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_cohort)

    with c_r:
        threads = [str(r["intra_threads"]) + "T" for r in onnx_b["cpu_latency_fp32"]]
        fig_lat = go.Figure()
        fig_lat.add_trace(
            go.Bar(
                name="FP32 ONNX Mean (ms)",
                x=threads,
                y=[r["mean_ms"] for r in onnx_b["cpu_latency_fp32"]],
                marker_color="#38bdf8",
                text=[f"{r['mean_ms']:.2f} ms" for r in onnx_b["cpu_latency_fp32"]],
                textposition="outside",
            )
        )
        fig_lat.add_trace(
            go.Bar(
                name="INT8 ONNX Mean (ms)",
                x=threads,
                y=[r["mean_ms"] for r in onnx_b["cpu_latency_int8"]],
                marker_color="#10b981",
                text=[f"{r['mean_ms']:.2f} ms" for r in onnx_b["cpu_latency_int8"]],
                textposition="outside",
            )
        )
        fig_lat.add_hline(
            y=20.0,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text="20 ms Real-Time Budget",
            annotation_position="top left",
        )
        fig_lat.update_layout(
            title="ONNX Runtime CPU Latency per 4.0 s Window (300 Runs)",
            xaxis_title="CPU Intra-Op Threads",
            yaxis_title="Latency (ms)",
            yaxis_range=[0, 22],
            barmode="group",
            height=310,
            margin=dict(l=20, r=20, t=42, b=72),
            legend=dict(orientation="h", yanchor="top", y=-0.36, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_lat)

    summary_md = REPORTS_DIR / "sanitizer_benchmark_summary.md"
    if summary_md.is_file():
        with st.expander("Detailed Benchmark Tables (PhysioNet EEGMMIDB, 109 Subjects)", expanded=False):
            clean_md = summary_md.read_text(encoding="utf-8").replace("\u2014", "-").replace("\u2013", "-")
            st.markdown(clean_md)


def main() -> None:
    engine = get_engine()
    _init_session_state()

    st.markdown(
        '<div class="cv-header"><span class="cv-brand">CortexVeil</span>'
        '<span class="cv-sub">On-device EEG privacy firewall (ONNX) and Ed25519 Neural Consent Container (.ncc) audit</span></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("EEG Input")
        source_mode = st.radio(
            "Stream Source",
            ["PhysioNet Subject (S001-S109)", "Upload .edf File"],
        )

        batch: SubjectBatch | None = None
        if source_mode == "PhysioNet Subject (S001-S109)":
            avail_subjs = engine.available_subjects
            default_idx = avail_subjs.index(15) if 15 in avail_subjs else 0
            subj_num = st.selectbox(
                "Subject (Held-Out Runs 12 & 14)",
                options=avail_subjs,
                index=default_idx,
                format_func=lambda s: f"S{s:03d}",
            )
            if engine.using_demo_fallback:
                st.caption("Demo subset active (S001, S004, S015). Run preprocess for all 109 subjects.")
            run_filter = st.selectbox(
                "Run Split",
                [
                    "Runs 12 & 14 (All Held-Out MI)",
                    "Run 12 (Left vs Right Fist)",
                    "Run 14 (Fists vs Feet)",
                ],
            )
            active_only = st.checkbox("Active Motor-Imagery Trials Only", value=True)
            batch = engine.get_subject_batch(
                subj_num, run_filter=run_filter, active_mi_only=active_only
            )
        else:
            uploaded = st.file_uploader("Upload 64-channel EEG (.edf)", type=["edf"])
            if uploaded is not None:
                try:
                    batch = engine.load_uploaded_edf(uploaded.getvalue(), uploaded.name)
                    st.info(f"Loaded {len(batch.windows_norm)} windows from {uploaded.name}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to parse EDF: {exc}")
                    st.stop()
            else:
                st.info("Upload a 64-channel .edf file or switch to PhysioNet subject selection.")
                st.stop()

        assert batch is not None
        max_w = len(batch.windows_norm) - 1
        if st.session_state.window_idx > max_w:
            st.session_state.window_idx = 0

        st.subheader("Epoch Playback")
        col_prev, col_next = st.columns(2)
        if col_prev.button("Previous", width="stretch"):
            st.session_state.window_idx = (st.session_state.window_idx - 1) % len(batch.windows_norm)
        if col_next.button("Next", width="stretch"):
            st.session_state.window_idx = (st.session_state.window_idx + 1) % len(batch.windows_norm)

        st.session_state.window_idx = st.slider(
            "Window Index (4.0 s)",
            min_value=0,
            max_value=max_w,
            value=st.session_state.window_idx,
        )
        auto_play = st.checkbox("Auto-Stream (1 Hz)", value=False)

        channel_group = st.selectbox(
            "Waveform Channel Group",
            options=list(CHANNEL_GROUPS.keys()),
            index=0,
        )

    # Top Interactive Firewall & Downstream App Gate
    g1, g2, g3 = st.columns([1.8, 1.8, 2.2])
    with g1:
        firewall_mode: FirewallMode = st.radio(
            "On-Device Privacy Firewall Mode",
            options=["OFF (Raw EEG)", "ON - INT8 ONNX", "ON - FP32 ONNX"],
            index=1,
            horizontal=True,
        )
    with g2:
        app_choice = st.selectbox(
            "Connected Downstream App",
            options=list(DOWNSTREAM_APP_PRESETS.keys()),
            index=0,
        )
        requested_task, request_raw_eeg = DOWNSTREAM_APP_PRESETS[app_choice]
    with g3:
        st.markdown("<div style='height: 1.05rem'></div>", unsafe_allow_html=True)
        b1, b2, b3, b4 = st.columns(4)
        btn_reissue = b1.button("Issue", help="Issue fresh Ed25519 .ncc manifest", width="stretch")
        btn_revoke_pre = b2.button("Revoke", help="Instant preimage kill-switch", width="stretch")
        btn_revoke_sig = b3.button("SigRev", help="Ed25519-signed revocation", width="stretch")
        btn_expire = b4.button("Expire", help="Simulate expired .ncc timestamp", width="stretch")

    subj_code = f"S{batch.subject_idx + 1:03d}" if batch.subject_idx is not None else batch.source_label
    consent_bundle = _ensure_consent(
        engine,
        subject_label=subj_code,
        firewall_mode=firewall_mode,
        permitted_tasks=st.session_state.permitted_tasks,
        force_reissue=(btn_reissue or btn_expire),
        expired=btn_expire,
    )
    consent_doc = consent_bundle["doc"]

    if btn_revoke_pre:
        st.session_state.crl.revoke_by_preimage(
            consent_doc["consent_id"],
            consent_doc["revocation"]["revocation_hash"],
            consent_bundle["revocation_secret_hex"],
            reason="dashboard_preimage_revocation",
        )
    if btn_revoke_sig:
        st.session_state.crl.revoke_by_signature(
            consent_doc,
            consent_bundle["private_key"],
            reason="dashboard_ed25519_revocation",
        )

    w_idx = st.session_state.window_idx
    true_event = batch.event_names[w_idx]
    true_subj_str = f"S{batch.subject_idx + 1:03d}" if batch.subject_idx is not None else None
    onnx_for_check = engine.onnx_paths.get(firewall_mode)
    checklist = engine.evaluate_consent_checklist(
        consent_doc=consent_doc,
        requested_task=requested_task,
        crl=st.session_state.crl,
        onnx_path=onnx_for_check,
        request_raw_eeg=request_raw_eeg,
    )

    blocked_error: str | None = None
    res: dict | None = None
    raw_ref: dict | None = None
    try:
        res = engine.run_firewall_and_decode(
            batch=batch,
            window_idx=w_idx,
            firewall_mode=firewall_mode,
            requested_task=requested_task,
            consent_doc=consent_doc,
            crl=st.session_state.crl,
            request_raw_eeg=request_raw_eeg,
        )
        if firewall_mode != "OFF (Raw EEG)":
            raw_ref = engine.run_firewall_and_decode(
                batch=batch,
                window_idx=w_idx,
                firewall_mode="OFF (Raw EEG)",
                requested_task=requested_task,
                consent_doc=consent_doc,
                crl=st.session_state.crl,
                request_raw_eeg=False,
            )
    except NCCError as exc:
        blocked_error = f"{type(exc).__name__}: {exc}"

    if blocked_error is not None:
        st.markdown(
            f'<div class="status-line status-blocked">[BLOCKED] {blocked_error}</div>',
            unsafe_allow_html=True,
        )
        st.warning(
            "Stream access halted by .ncc policy. Click Issue or select an authorized downstream app."
        )
    else:
        assert res is not None
        firewall_on = firewall_mode != "OFF (Raw EEG)"
        aac_action = AAC_COMMAND_MAP.get(res["mi2_pred"], res["mi2_pred"])
        if firewall_on:
            st.markdown(
                f'<div class="status-line status-active">[ACTIVE] {firewall_mode} ({res["sanitize_ms"]:.2f} ms CPU) | .ncc Verified ({requested_task}) | Window {w_idx + 1}/{res["n_windows"]} (Run {int(batch.run_ids[w_idx])} - {true_event}) | AAC Command: {aac_action}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-line status-bypass">[BYPASSED] Raw EEG stream exposed | Window {w_idx + 1}/{res["n_windows"]} (Run {int(batch.run_ids[w_idx])} - {true_event}) | AAC Command: {aac_action}</div>',
                unsafe_allow_html=True,
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        if res["id_run_acc"] is not None:
            raw_id_str = (
                f"{(res['id_run_acc'] - raw_ref['id_run_acc']) * 100:+.1f} pp vs Raw"
                if raw_ref and raw_ref["id_run_acc"] is not None
                else "Chance: 0.92%"
            )
            k1.metric(
                f"Subject-ID Leakage ({true_subj_str})",
                f"{res['id_run_acc']:.1%}",
                delta=raw_id_str,
                delta_color="inverse",
            )
        else:
            k1.metric("Predicted Subject (Window)", res["id_pred_window"], "Unknown Upload")

        k2.metric(
            "True Subject Rank (109)",
            f"#{res['true_subj_rank']} / 109" if batch.subject_idx is not None else "N/A",
            f"p = {res['true_subj_prob']:.2%}",
        )

        mi2_val = f"{res['mi2_run_acc']:.1%}" if res["mi2_run_acc"] is not None else res["mi2_pred"]
        mi2_delta = (
            f"{(res['mi2_run_acc'] - raw_ref['mi2_run_acc']) * 100:+.1f} pp vs Raw"
            if (raw_ref and raw_ref["mi2_run_acc"] is not None and res["mi2_run_acc"] is not None)
            else f"Pred: {res['mi2_pred']}"
        )
        k3.metric("MI-2 Utility (L vs R)", mi2_val, mi2_delta)

        mi4_val = f"{res['mi4_run_acc']:.1%}" if res["mi4_run_acc"] is not None else res["mi4_pred"]
        mi4_delta = (
            f"{(res['mi4_run_acc'] - raw_ref['mi4_run_acc']) * 100:+.1f} pp vs Raw"
            if (raw_ref and raw_ref["mi4_run_acc"] is not None and res["mi4_run_acc"] is not None)
            else f"Pred: {res['mi4_pred']}"
        )
        k4.metric("MI-4 Utility (4-Class)", mi4_val, mi4_delta)

        k5.metric(
            "ONNX CPU Latency",
            f"{res['sanitize_ms']:.2f} ms" if firewall_on else "0.00 ms",
            (
                "< 20.0 ms budget"
                if res["sanitize_ms"] < 20.0
                else "Over budget"
            )
            if firewall_on
            else "Bypassed",
            delta_color="normal" if firewall_on else "off",
        )

        posthoc_parts = []
        if res.get("posthoc_run_acc") is not None:
            posthoc_parts.append(
                f"Post-Hoc Auditor A_audit ({true_subj_str}): <b>{res['posthoc_run_acc']:.1%}</b> (win pred: {res['posthoc_pred_window']})"
            )
        if res.get("adapted_mi2_run_acc") is not None:
            posthoc_parts.append(
                f"Adapted MI-2: <b>{res['adapted_mi2_run_acc']:.1%}</b> ({res['adapted_mi2_pred']})"
            )
        if res.get("adapted_mi4_run_acc") is not None:
            posthoc_parts.append(
                f"Adapted MI-4: <b>{res['adapted_mi4_run_acc']:.1%}</b> ({res['adapted_mi4_pred']})"
            )
        if posthoc_parts:
            st.markdown(
                f'<div class="cv-posthoc-strip">{" &nbsp;|&nbsp; ".join(posthoc_parts)}</div>',
                unsafe_allow_html=True,
            )

    tab_live, tab_bench, tab_ncc, tab_bids = st.tabs(
        ["Live Privacy & Signal Audit", "Cohort Benchmarks", "Consent Manifest (.ncc)", "BIDS Export"]
    )

    with tab_live:
        if blocked_error is not None:
            st.dataframe(pd.DataFrame(checklist), height=250, width="stretch", hide_index=True)
        else:
            assert res is not None
            firewall_on = firewall_mode != "OFF (Raw EEG)"
            ch_l, ch_r = st.columns(2)
            with ch_l:
                st.plotly_chart(_plot_attacker_top5(res, true_subj_str))
            with ch_r:
                st.plotly_chart(_plot_mi_probs(res, true_event))

            st.plotly_chart(_plot_epoch_timeline(res["timeline"], w_idx))

            wv_l, wv_r = st.columns(2)
            with wv_l:
                st.plotly_chart(
                    _plot_waveforms(
                        res["raw_window"], res["output_window"], firewall_on, channel_group
                    )
                )
            with wv_r:
                st.plotly_chart(_plot_psd(res, firewall_on))

    with tab_bench:
        _render_cohort_tab(engine)

    with tab_ncc:
        ncc_l, ncc_r = st.columns([1.05, 1.55])
        with ncc_l:
            st.subheader("Policy Configuration & Gate Ledger")
            updated_tasks = st.multiselect(
                "Permitted Tasks in Issued .ncc",
                options=[
                    "motor_imagery:left_right",
                    "motor_imagery:4class",
                    "aac:binary_switch",
                ],
                default=st.session_state.permitted_tasks,
            )
            if updated_tasks and updated_tasks != st.session_state.permitted_tasks:
                st.session_state.permitted_tasks = updated_tasks
                st.rerun()

            st.dataframe(pd.DataFrame(checklist), height=225, width="stretch", hide_index=True)
            st.download_button(
                "Download Signed .ncc",
                data=json.dumps(consent_doc, indent=2),
                file_name=f"{consent_doc['subject']['bids_subject_id']}_eeg.ncc",
                mime="application/json",
            )
        with ncc_r:
            st.subheader("Ed25519 Signed .ncc Sidecar")
            st.json(consent_doc, expanded=1)

    with tab_bids:
        if st.button("Export BIDS Sanitized Recording (.edf + .json + .tsv + .ncc)", type="primary"):
            onnx_export_mode = "ON - INT8 ONNX" if firewall_mode == "OFF (Raw EEG)" else firewall_mode
            onnx_p = engine.onnx_paths[onnx_export_mode]
            sess = engine.onnx_sessions[onnx_export_mode]
            san_all = sess.run(["eeg_sanitized"], {"eeg_raw": batch.windows_norm})[0]
            bids_out = OUTPUTS_DIR / "bids_dashboard_exports"
            sub_lbl = f"{batch.subject_idx + 1:03d}" if batch.subject_idx is not None else "custom01"
            export_res = export_bids_sanitized_recording(
                bids_root=bids_out,
                subject_label=sub_lbl,
                task_label="motorimagery",
                run_label=f"{int(batch.run_ids[0]):02d}",
                sanitized_windows=san_all,
                event_labels=batch.event_names,
                private_key=consent_bundle["private_key"],
                onnx_path=onnx_p,
                permitted_tasks=st.session_state.permitted_tasks,
                sanitizer_runtime="onnxruntime-int8" if "INT8" in onnx_export_mode else "onnxruntime-fp32",
                privacy_attestation=consent_doc["sanitization"].get("privacy_attestation"),
                crl_uri="file://crl.json",
            )
            st.session_state.bids_export_res = export_res

        if st.session_state.bids_export_res is not None:
            st.json(st.session_state.bids_export_res, expanded=1)

    if auto_play and blocked_error is None:
        time.sleep(0.8)
        st.session_state.window_idx = (st.session_state.window_idx + 1) % len(batch.windows_norm)
        st.rerun()


if __name__ == "__main__":
    main()
