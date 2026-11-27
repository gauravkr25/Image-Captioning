from __future__ import annotations

import streamlit as st


DESIGN_TOKENS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --vl-bg-primary: #080B14;
    --vl-bg-secondary: #0D1220;
    --vl-bg-elevated: #121A2B;
    --vl-glass: rgba(255, 255, 255, 0.045);
    --vl-glass-hover: rgba(255, 255, 255, 0.075);
    --vl-accent-primary: #806BFF;
    --vl-accent-secondary: #39C6F2;
    --vl-highlight: #A78BFA;
    --vl-text-primary: #F4F5FA;
    --vl-text-secondary: #9AA5B8;
    --vl-text-muted: #657187;
    --vl-border: rgba(255, 255, 255, 0.09);
    --vl-border-strong: rgba(128, 107, 255, 0.35);
    --vl-success: #36D399;
    --vl-error: #FB7185;
    --vl-gradient: linear-gradient(135deg, #806BFF 0%, #5B7CFF 50%, #39C6F2 100%);
    --vl-gradient-subtle: linear-gradient(135deg, rgba(128, 107, 255, 0.14) 0%, rgba(57, 198, 242, 0.08) 100%);
    --vl-radius-sm: 8px;
    --vl-radius-md: 14px;
    --vl-radius-lg: 20px;
    --vl-shadow-card: 0 12px 40px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    --vl-shadow-glow: 0 0 32px rgba(128, 107, 255, 0.18), 0 0 18px rgba(57, 198, 242, 0.1);
}

/* Base app shell & atmospheric lighting */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--vl-text-primary);
    background-color: var(--vl-bg-primary);
}

.stApp {
    background-color: var(--vl-bg-primary) !important;
    background-image:
        radial-gradient(ellipse 65% 45% at 15% -5%, rgba(128, 107, 255, 0.14), transparent 60%),
        radial-gradient(ellipse 55% 40% at 88% 8%, rgba(57, 198, 242, 0.10), transparent 55%),
        radial-gradient(ellipse 50% 40% at 50% 100%, rgba(128, 107, 255, 0.06), transparent 65%);
    background-attachment: fixed;
}

/* Subtle grid texture overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(255, 255, 255, 0.018) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.018) 1px, transparent 1px);
    background-size: 48px 48px;
    mask-image: radial-gradient(ellipse 80% 70% at 50% 20%, black 20%, transparent 80%);
    z-index: 0;
}

.main .block-container {
    max-width: 1320px;
    padding-top: 1.5rem !important;
    padding-bottom: 4rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    position: relative;
    z-index: 1;
}

/* Hide default Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(8, 11, 20, 0.72) !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-bottom: 1px solid var(--vl-border);
}

/* Typography */
h1, h2, h3, h4, .vl-heading {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.025em;
    color: var(--vl-text-primary);
}

code, pre, .vl-mono {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0F1D 0%, #080B14 100%) !important;
    border-right: 1px solid var(--vl-border) !important;
    box-shadow: 4px 0 24px rgba(0, 0, 0, 0.35);
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem;
    padding-left: 0.9rem;
    padding-right: 0.9rem;
}

/* Brand block in sidebar */
.vl-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0.5rem 0.4rem 1.1rem 0.4rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--vl-border);
}

.vl-brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, rgba(128, 107, 255, 0.25), rgba(57, 198, 242, 0.18));
    border: 1px solid rgba(128, 107, 255, 0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 20px rgba(128, 107, 255, 0.22);
    flex-shrink: 0;
}

.vl-brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--vl-text-primary);
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.vl-brand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 500;
    letter-spacing: 0.14em;
    color: var(--vl-accent-secondary);
    text-transform: uppercase;
    margin-top: 2px;
}

.vl-nav-section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: var(--vl-text-muted);
    text-transform: uppercase;
    padding: 0.5rem 0.4rem 0.35rem 0.4rem;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    justify-content: flex-start !important;
    text-align: left !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    color: var(--vl-text-secondary) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    padding: 0.58rem 0.85rem !important;
    transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
    margin-bottom: 2px;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--vl-text-primary) !important;
    border-color: var(--vl-border) !important;
    transform: translateX(2px);
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, rgba(128, 107, 255, 0.22) 0%, rgba(57, 198, 242, 0.12) 100%) !important;
    border: 1px solid rgba(128, 107, 255, 0.45) !important;
    color: var(--vl-text-primary) !important;
    box-shadow: 0 4px 18px rgba(128, 107, 255, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
}

/* Primary & Secondary Main Buttons */
.main .stButton > button,
.main .stDownloadButton > button {
    border-radius: 11px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.58rem 1.2rem !important;
    transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
    border: 1px solid var(--vl-border) !important;
    background: var(--vl-glass) !important;
    color: var(--vl-text-primary) !important;
}

.main .stButton > button:hover,
.main .stDownloadButton > button:hover {
    background: var(--vl-glass-hover) !important;
    border-color: rgba(167, 139, 250, 0.4) !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
}

.main .stButton > button[kind="primary"] {
    background: var(--vl-gradient) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 24px rgba(128, 107, 255, 0.32) !important;
}

.main .stButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(128, 107, 255, 0.45) !important;
}

.main .stButton > button:focus-visible,
.main .stDownloadButton > button:focus-visible,
section[data-testid="stSidebar"] .stButton > button:focus-visible {
    outline: 2px solid var(--vl-accent-secondary) !important;
    outline-offset: 2px !important;
}

/* Top Navigation Bar */
.vl-topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    padding: 0.85rem 1.25rem;
    margin-bottom: 1.6rem;
    background: rgba(13, 18, 32, 0.72);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--vl-border);
    border-radius: var(--vl-radius-md);
    box-shadow: var(--vl-shadow-card);
}

.vl-breadcrumb {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--vl-text-muted);
    letter-spacing: 0.04em;
    margin-bottom: 2px;
}

.vl-breadcrumb span {
    color: var(--vl-highlight);
}

.vl-page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--vl-text-primary);
    margin: 0;
    line-height: 1.2;
}

.vl-status-group {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}

.vl-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 0.36rem 0.75rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid var(--vl-border);
    color: var(--vl-text-secondary);
}

.vl-pill-success {
    border-color: rgba(54, 211, 153, 0.32);
    background: rgba(54, 211, 153, 0.08);
    color: var(--vl-success);
}

.vl-pill-accent {
    border-color: rgba(128, 107, 255, 0.35);
    background: rgba(128, 107, 255, 0.1);
    color: var(--vl-highlight);
}

.vl-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--vl-success);
    box-shadow: 0 0 10px var(--vl-success);
    animation: vl-pulse 2.2s ease-in-out infinite;
}

.vl-dot-warn {
    background: #F59E0B;
    box-shadow: 0 0 10px #F59E0B;
}

/* Glass Cards */
.vl-card {
    background: var(--vl-glass);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid var(--vl-border);
    border-radius: var(--vl-radius-lg);
    padding: 1.45rem 1.55rem;
    box-shadow: var(--vl-shadow-card);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    animation: vl-fade-up 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.vl-card:hover {
    border-color: rgba(128, 107, 255, 0.28);
    box-shadow: 0 16px 46px rgba(0, 0, 0, 0.5), 0 0 24px rgba(128, 107, 255, 0.08);
}

.vl-card-elevated {
    background: linear-gradient(160deg, rgba(18, 26, 43, 0.88) 0%, rgba(13, 18, 32, 0.92) 100%);
    border: 1px solid var(--vl-border);
    border-radius: var(--vl-radius-lg);
    padding: 1.5rem;
    box-shadow: var(--vl-shadow-card);
}

/* Hero Section */
.vl-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(18, 26, 43, 0.9) 0%, rgba(13, 18, 32, 0.95) 60%, rgba(18, 22, 42, 0.9) 100%);
    border: 1px solid rgba(128, 107, 255, 0.25);
    border-radius: 24px;
    padding: 2.6rem 2.5rem;
    margin-bottom: 1.6rem;
    box-shadow: var(--vl-shadow-card), var(--vl-shadow-glow);
    animation: vl-fade-up 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.vl-hero::after {
    content: "";
    position: absolute;
    top: -40%;
    right: -10%;
    width: 420px;
    height: 420px;
    background: radial-gradient(circle, rgba(128, 107, 255, 0.22) 0%, rgba(57, 198, 242, 0.1) 45%, transparent 72%);
    filter: blur(24px);
    pointer-events: none;
}

.vl-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0.32rem 0.8rem;
    border-radius: 999px;
    background: rgba(128, 107, 255, 0.14);
    border: 1px solid rgba(128, 107, 255, 0.34);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--vl-highlight);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

.vl-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.1rem, 3.6vw, 3.25rem);
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.03em;
    margin: 0 0 0.9rem 0;
    background: linear-gradient(135deg, #FFFFFF 0%, #D8D4FF 48%, #39C6F2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.vl-hero-subtitle {
    font-size: 1.04rem;
    line-height: 1.6;
    color: var(--vl-text-secondary);
    max-width: 600px;
    margin: 0;
}

/* Metric Cards */
.vl-metric-card {
    background: var(--vl-glass);
    border: 1px solid var(--vl-border);
    border-radius: 16px;
    padding: 1.2rem 1.3rem;
    height: 100%;
    transition: transform 0.22s ease, border-color 0.22s ease;
    animation: vl-fade-up 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.vl-metric-card:hover {
    transform: translateY(-2px);
    border-color: rgba(57, 198, 242, 0.32);
}

.vl-metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--vl-text-muted);
    margin-bottom: 0.45rem;
}

.vl-metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--vl-text-primary);
    line-height: 1.15;
}

.vl-metric-sub {
    font-size: 0.78rem;
    color: var(--vl-text-secondary);
    margin-top: 0.35rem;
}

/* Upload Dropzone Enhancement */
.vl-dropzone-header {
    background: linear-gradient(145deg, rgba(128, 107, 255, 0.08) 0%, rgba(57, 198, 242, 0.04) 100%);
    border: 1px dashed rgba(128, 107, 255, 0.42);
    border-radius: 18px;
    padding: 1.6rem 1.4rem;
    text-align: center;
    margin-bottom: 0.9rem;
    transition: all 0.25s ease;
}

.vl-dropzone-header:hover {
    border-color: var(--vl-accent-secondary);
    background: linear-gradient(145deg, rgba(128, 107, 255, 0.12) 0%, rgba(57, 198, 242, 0.08) 100%);
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(18, 26, 43, 0.65) !important;
    border: 1px dashed rgba(128, 107, 255, 0.42) !important;
    border-radius: 16px !important;
    padding: 1.4rem !important;
    transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--vl-accent-secondary) !important;
    box-shadow: 0 0 24px rgba(57, 198, 242, 0.14) !important;
}

/* Caption Result Editorial Card */
.vl-result-shell {
    position: relative;
    border-radius: 20px;
    padding: 1px;
    background: linear-gradient(135deg, rgba(128, 107, 255, 0.65), rgba(57, 198, 242, 0.45), rgba(167, 139, 250, 0.25));
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.55), 0 0 36px rgba(128, 107, 255, 0.16);
    animation: vl-reveal 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
    margin-bottom: 1.2rem;
}

.vl-result-inner {
    background: linear-gradient(160deg, #101729 0%, #0B101E 100%);
    border-radius: 19px;
    padding: 1.8rem 1.8rem;
}

.vl-caption-quote {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.35rem, 2.2vw, 1.9rem);
    font-weight: 600;
    line-height: 1.32;
    color: var(--vl-text-primary);
    letter-spacing: -0.015em;
    margin: 0.9rem 0 1.1rem 0;
}

/* Animated Lab Scanning Overlay */
.vl-scanner-box {
    position: relative;
    overflow: hidden;
    border-radius: 18px;
    background: linear-gradient(155deg, #0E1526 0%, #090E1B 100%);
    border: 1px solid rgba(128, 107, 255, 0.45);
    padding: 1.8rem;
    box-shadow: 0 0 35px rgba(128, 107, 255, 0.2), inset 0 0 28px rgba(57, 198, 242, 0.08);
    margin: 0.8rem 0 1.2rem 0;
}

.vl-scan-beam {
    position: absolute;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, #806BFF, #39C6F2, transparent);
    box-shadow: 0 0 18px #39C6F2, 0 0 30px #806BFF;
    animation: vl-scan 2.2s ease-in-out infinite;
}

.vl-spinner-ring {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    border: 2.5px solid rgba(128, 107, 255, 0.2);
    border-top-color: #39C6F2;
    border-right-color: #806BFF;
    animation: vl-spin 1s linear infinite;
    flex-shrink: 0;
}

.vl-indeterminate-bar {
    height: 4px;
    width: 100%;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
    margin-top: 1.1rem;
}

.vl-indeterminate-fill {
    height: 100%;
    width: 38%;
    border-radius: 999px;
    background: var(--vl-gradient);
    animation: vl-indeterminate 1.6s ease-in-out infinite;
}

.vl-stage-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1rem;
}

.vl-stage-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    background: rgba(128, 107, 255, 0.12);
    border: 1px solid rgba(128, 107, 255, 0.28);
    color: var(--vl-text-secondary);
}

/* Architecture Pipeline */
.vl-pipeline-wrap {
    background: linear-gradient(160deg, rgba(18, 26, 43, 0.85) 0%, rgba(11, 16, 30, 0.94) 100%);
    border: 1px solid var(--vl-border);
    border-radius: 22px;
    padding: 2rem 1.5rem;
    margin-bottom: 1.6rem;
    box-shadow: var(--vl-shadow-card);
}

.vl-pipeline-node {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(128, 107, 255, 0.35);
    border-radius: 14px;
    padding: 0.95rem 1.2rem;
    text-align: center;
    box-shadow: 0 0 22px rgba(128, 107, 255, 0.12);
    transition: transform 0.22s ease, border-color 0.22s ease;
}

.vl-pipeline-node:hover {
    transform: translateY(-2px);
    border-color: var(--vl-accent-secondary);
}

.vl-pipeline-connector {
    display: flex;
    justify-content: center;
    align-items: center;
    height: 30px;
    position: relative;
}

.vl-pipeline-line {
    width: 2px;
    height: 100%;
    background: linear-gradient(180deg, #806BFF, #39C6F2);
    position: relative;
    overflow: hidden;
}

.vl-pipeline-line::after {
    content: "";
    position: absolute;
    top: -12px;
    left: -2px;
    width: 6px;
    height: 12px;
    border-radius: 999px;
    background: #FFFFFF;
    box-shadow: 0 0 10px #39C6F2;
    animation: vl-flow-down 1.8s linear infinite;
}

/* Empty State */
.vl-empty-state {
    text-align: center;
    padding: 3rem 1.8rem;
    background: rgba(255, 255, 255, 0.025);
    border: 1px dashed var(--vl-border);
    border-radius: 20px;
}

/* Tabs, Inputs, Expanders, Dataframes */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255, 255, 255, 0.03);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid var(--vl-border);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    color: var(--vl-text-secondary) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.45rem 1rem !important;
}

.stTabs [aria-selected="true"] {
    background: rgba(128, 107, 255, 0.2) !important;
    color: var(--vl-text-primary) !important;
    border: 1px solid rgba(128, 107, 255, 0.4) !important;
}

.stSelectbox > div > div,
.stMultiSelect > div > div,
.stTextInput > div > div > input {
    background-color: rgba(18, 26, 43, 0.85) !important;
    border: 1px solid var(--vl-border) !important;
    border-radius: 10px !important;
    color: var(--vl-text-primary) !important;
}

div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--vl-border) !important;
    border-radius: 14px !important;
}

div[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid var(--vl-border);
}

/* Animations */
@keyframes vl-fade-up {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes vl-reveal {
    from { opacity: 0; transform: scale(0.985) translateY(8px); }
    to { opacity: 1; transform: scale(1) translateY(0); }
}

@keyframes vl-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.55; transform: scale(0.86); }
}

@keyframes vl-scan {
    0% { top: 0%; opacity: 0.2; }
    15% { opacity: 1; }
    85% { opacity: 1; }
    100% { top: 98%; opacity: 0.2; }
}

@keyframes vl-spin {
    to { transform: rotate(360deg); }
}

@keyframes vl-indeterminate {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(300%); }
}

@keyframes vl-flow-down {
    0% { top: -12px; opacity: 0; }
    30% { opacity: 1; }
    100% { top: 100%; opacity: 0; }
}

/* Reduced Motion Support */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

/* Responsive Adjustments */
.vl-hero-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(0, 0.85fr);
    gap: 28px;
    align-items: center;
}

@media (max-width: 860px) {
    .vl-hero-grid {
        grid-template-columns: 1fr;
        gap: 18px;
    }
}

@media (max-width: 768px) {
    .main .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .vl-hero {
        padding: 1.6rem 1.3rem;
    }
    .vl-topnav {
        padding: 0.75rem 1rem;
    }
    .vl-result-inner {
        padding: 1.25rem;
    }
}
</style>
"""

REDUCED_MOTION_OVERRIDE_CSS = """
<style>
*, *::before, *::after {
    animation: none !important;
    transition: none !important;
}
</style>
"""


def inject_styles(reduced_motion: bool = False) -> None:
    """Inject the VisionLab AI design system tokens and styles."""
    st.markdown(DESIGN_TOKENS_CSS, unsafe_allow_html=True)
    if reduced_motion:
        st.markdown(REDUCED_MOTION_OVERRIDE_CSS, unsafe_allow_html=True)
