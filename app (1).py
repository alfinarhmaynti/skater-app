"""Menjalankan modul SKATER secara mandiri:  streamlit run app.py"""
import streamlit as st
from skater_module import render_skater_module

st.set_page_config(page_title="Aplikasi SKATER", layout="wide")
render_skater_module()
