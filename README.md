# 📊 DataMate AI — AI Data Analysis Assistant

DataMate AI adalah chatbot asisten analisis data berbasis AI yang memungkinkan pengguna mengeksplorasi dan menganalisis dataset menggunakan bahasa natural (NLP) tanpa perlu menulis query SQL atau rumus manual.

## 🚀 Fitur Utama
- **Natural Language Data Querying**: Menjawab pertanyaan agregasi, ranking, dan perbandingan metrik penjualan secara otomatis.
- **AI Agent & Tools**: Ditenagai oleh ReAct Agent (LangGraph) dan Google Gemini Flash yang secara cerdas memanggil fungsi analitis data Pandas.
- **Conversational Memory**: Mempertahankan konteks pertanyaan sebelumnya menggunakan `InMemorySaver`.
- **Interactive UI**: Antarmuka berbasis Streamlit dengan visualisasi data, pengaturan parameter model, dan kontrol sesi.
- **Safe & Robust**: Dilengkapi filter out-of-domain prompt dan penanganan error dataset yang aman.

## 🛠️ Tech Stack
- **Framework UI**: Streamlit
- **LLM**: Google Gemini (via `ChatGoogleGenerativeAI`)
- **Agent Orchestration**: LangGraph & LangChain
- **Data Processing**: Pandas
- **Tunneling**: Cloudflare Tunnel / Localtunnel / ngrok

## 📁 Struktur Project
```text
datamate-ai/
├── app.py
├── data/
│   └── sales_data.csv
├── requirements.txt
├── .gitignore
└── README.md
