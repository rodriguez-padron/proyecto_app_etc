# src/ui/help_snippets.py
import streamlit as st

def tip(text: str):
    st.caption(f"ℹ️ {text}")
