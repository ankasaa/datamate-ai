# ==============================================================================
# DataMate AI — AI Data Analysis Assistant
# Final Project Hacktiv8
# ==============================================================================

import os
import time
import uuid
import pandas as pd
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver

# ── Konfigurasi Halaman ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataMate AI - Data Analysis Assistant",
    page_icon="📊",
    layout="wide"
)

# ── Path Dataset ──────────────────────────────────────────────────────────────
CSV_FILE_PATH = "data/sales_data.csv"

# ── Definisi Tools untuk AI Agent ─────────────────────────────────────────────
def get_dataset_info() -> str:
    """Mengembalikan informasi struktur dataset seperti jumlah baris, kolom,
    nama kolom, dan tipe datanya. Gunakan tool ini pertama kali untuk memahami dataset."""
    try:
        df = pd.read_csv(CSV_FILE_PATH)
        total_rows, total_cols = df.shape
        columns_info = ", ".join([f"{col} ({dtype})" for col, dtype in zip(df.columns, df.dtypes)])
        return f"Dataset memiliki {total_rows} baris dan {total_cols} kolom. Kolom tersedia: {columns_info}"
    except Exception as e:
        return f"Error saat membaca dataset: {e}"

def calculate_metrics(column_name: str, operation: str) -> str:
    """Menghitung metrik agregasi pada kolom numerik tertentu.

    Args:
        column_name: Nama kolom yang ingin dihitung (contoh: 'Revenue', 'Quantity', 'Price').
        operation: Jenis operasi statistik ('sum', 'mean', 'max', 'min', 'count').
    """
    try:
        df = pd.read_csv(CSV_FILE_PATH)
        if column_name not in df.columns:
            return f"Kolom '{column_name}' tidak ditemukan. Kolom yang ada: {list(df.columns)}"

        op = operation.lower()
        if op == "sum":
            val = df[column_name].sum()
            return f"Total sum dari {column_name} adalah {val:,.2f}"
        elif op == "mean":
            val = df[column_name].mean()
            return f"Rata-rata (mean) dari {column_name} adalah {val:,.2f}"
        elif op == "max":
            val = df[column_name].max()
            return f"Nilai maksimum dari {column_name} adalah {val:,.2f}"
        elif op == "min":
            val = df[column_name].min()
            return f"Nilai minimum dari {column_name} adalah {val:,.2f}"
        elif op == "count":
            val = df[column_name].count()
            return f"Jumlah data (count) pada {column_name} adalah {val}"
        else:
            return f"Operasi '{operation}' tidak didukung. Gunakan: sum, mean, max, min, atau count."
    except Exception as e:
        return f"Error saat melakukan perhitungan: {e}"

def query_top_breakdown(group_by_column: str, metric_column: str = "Revenue", top_n: int = 3) -> str:
    """Mengelompokkan data berdasarkan kategori tertentu dan menampilkan urutan teratas berdasarkan metrik.

    Args:
        group_by_column: Kolom untuk pengelompokan (contoh: 'Product', 'Region', 'Category').
        metric_column: Kolom numerik yang dijumlahkan (default: 'Revenue' atau 'Quantity').
        top_n: Jumlah data teratas yang ingin ditampilkan (default: 3).
    """
    try:
        df = pd.read_csv(CSV_FILE_PATH)
        if group_by_column not in df.columns or metric_column not in df.columns:
            return f"Kolom tidak valid. Kolom yang ada: {list(df.columns)}"

        grouped = df.groupby(group_by_column)[metric_column].sum().reset_index()
        sorted_df = grouped.sort_values(by=metric_column, ascending=False).head(top_n)

        results = []
        for _, row in sorted_df.iterrows():
            results.append(f"{row[group_by_column]}: {row[metric_column]:,.2f}")

        return f"Top {top_n} {group_by_column} berdasarkan total {metric_column}:\n" + "\n".join(results)
    except Exception as e:
        return f"Error saat melakukan breakdown data: {e}"

# ── Sidebar: Pengaturan & Konfigurasi ─────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    # Input API Key (bisa input manual atau deteksi otomatis dari environment)
    env_api_key = os.environ.get("GOOGLE_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_api_key,
        type="password",
        help="Masukkan Google Gemini API Key Anda"
    )

    # Model Selection
    selected_model = st.selectbox(
        "Gemini Model",
        ("gemini-2.5-flash", "gemini-2.5-flash-lite"),
        index=0
    )

    # Temperature Slider
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.1,
        help="Nilai lebih rendah menghasilkan respons analitis yang lebih konsisten dan presisi."
    )

    st.divider()

    # Preview Dataset
    st.subheader("📂 Active Dataset")
    if os.path.exists(CSV_FILE_PATH):
        st.success(f"Loaded: `{CSV_FILE_PATH}`")
        df_preview = pd.read_csv(CSV_FILE_PATH)
        with st.expander("Preview 5 Baris Data"):
            st.dataframe(df_preview.head(5), use_container_width=True)
    else:
        st.error("Dataset `sales_data.csv` tidak ditemukan!")

    st.divider()

    # Reset Percakapan Button
    if st.button("🗑️ Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pop("agent_executor", None)
        st.rerun()

# ── Validasi API Key ──────────────────────────────────────────────────────────
if not api_key_input:
    st.info("💡 Silakan masukkan Google Gemini API Key di panel sidebar untuk memulai percakapan.", icon="🔑")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key_input

# ── Inisialisasi Session State ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Halo! Saya **DataMate AI**, asisten analisis data Anda. Silakan ajukan pertanyaan seputar dataset penjualan!"}
    ]

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "agent_executor" not in st.session_state:
    data_tools = [get_dataset_info, calculate_metrics, query_top_breakdown]

    system_instruction = """Anda adalah DataMate AI, seorang asisten analisis data cerdas yang ramah dan profesional.
Tugas utama Anda adalah membantu pengguna memahami dan menganalisis dataset penjualan (sales_data.csv).

Aturan & Panduan:
1. Selalu gunakan tools yang tersedia untuk mengambil fakta dan angka dari dataset. Jangan pernah mengarang angka.
2. Jika belum mengetahui struktur dataset, panggil tool `get_dataset_info` terlebih dahulu.
3. Jawablah dengan ringkas, jelas, dan gunakan format Bahasa Indonesia yang rapi dan mudah dimengerti.
4. Jika pengguna bertanya hal di luar data analisis (out-of-domain), tolak dengan sopan dan ingatkan fokus Anda.
5. Pertahankan konteks percakapan sebelumnya untuk menjawab pertanyaan berkelanjutan pengguna."""

    llm = ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=temperature,
        google_api_key=api_key_input
    )

    memory = InMemorySaver()

    st.session_state.agent_executor = create_react_agent(
        model=llm,
        tools=data_tools,
        prompt=system_instruction,
        checkpointer=memory
    )

# ── Tampilan Utama (Chat UI) ──────────────────────────────────────────────────
st.title("📊 DataMate AI")
st.caption("AI Data Analysis Assistant — Powered by Gemini & LangGraph")

# Tampilkan Riwayat Percakapan
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input Chat
prompt = st.chat_input("Tanyakan sesuatu tentang data Anda (contoh: Berapa total revenue?)...")

if prompt:
    # 1. Tampilkan pesan user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Proses respons via LangGraph Agent
    with st.chat_message("assistant"):
        with st.spinner("Menganalisis data..."):
            try:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                response = st.session_state.agent_executor.invoke(
                    {"messages": [{"role": "user", "content": prompt}]},
                    config=config
                )
                answer = response["messages"][-1].content
            except Exception as e:
                answer = f"Terjadi kesalahan saat memproses pertanyaan: {e}"

            st.markdown(answer)

    # 3. Simpan ke session history
    st.session_state.messages.append({"role": "assistant", "content": answer})
