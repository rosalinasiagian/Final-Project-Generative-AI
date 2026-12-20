"""
Asisten Resep Masakan Indonesia — UI Streamlit
Proyek 2: Fine-Tuning Local LLM

Menjalankan model hasil fine-tuning (Qwen2.5-1.5B + QLoRA) yang sudah
di-deploy ke Ollama dengan nama `resep-id`.

Cara menjalankan:
    1. Pastikan Ollama berjalan dan model sudah dibuat:
         ollama create resep-id -f Modelfile
    2. pip install -r requirements.txt
    3. streamlit run app.py
"""

import json
import time

import requests
import streamlit as st

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "resep-id"

# Format kalimat sama dengan salah satu template data latih
PROMPT_TEMPLATE = "Buatkan resep masakan rumahan dari bahan berikut: {bahan}."

CONTOH_BAHAN = [
    "tempe, kecap manis, cabai rawit, bawang merah",
    "ayam, kunyit, serai, daun jeruk, santan",
    "udang, telur, bawang bombay, saus tiram",
    "tahu, tauge, kacang tanah, bawang putih",
    "daging sapi, kecap manis, jahe, daun bawang",
    "ikan nila, tomat, cabai merah, kemangi",
]

st.set_page_config(page_title="Asisten Resep Indonesia", page_icon="🍳", layout="centered")


# ---------- Koneksi ke Ollama ----------
@st.cache_data(ttl=10, show_spinner=False)
def daftar_model():
    """Ambil daftar model lokal. None = Ollama tidak bisa dihubungi."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return None


def stream_resep(model, bahan, temperature, stats):
    """Kirim prompt ke Ollama dan kembalikan potongan jawaban secara streaming.
    System prompt tidak dikirim di sini karena sudah tertanam di Modelfile."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(bahan=bahan)}],
        "stream": True,
        "options": {"temperature": temperature},
    }
    t0 = time.time()
    with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=300) as r:
        if r.status_code == 404:
            raise RuntimeError(f"Model '{model}' belum ada di Ollama.")
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("message", {}).get("content"):
                if "first_token" not in stats:
                    stats["first_token"] = time.time() - t0
                yield chunk["message"]["content"]
            if chunk.get("done"):
                stats["total"] = time.time() - t0
                n, dur = chunk.get("eval_count", 0), chunk.get("eval_duration", 0)
                stats["tokens"] = n
                stats["tps"] = n / (dur / 1e9) if dur else 0


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    models = daftar_model()
    if models is None:
        st.error("Ollama tidak terhubung.\n\nBuka aplikasi Ollama, lalu muat ulang halaman ini.")
        model = DEFAULT_MODEL
    else:
        pilihan = [m for m in models if m.split(":")[0] == DEFAULT_MODEL] or models or [DEFAULT_MODEL]
        model = st.selectbox("Model", pilihan + [m for m in models if m not in pilihan])
        if not any(m.split(":")[0] == DEFAULT_MODEL for m in models):
            st.warning(f"Model `{DEFAULT_MODEL}` belum dibuat. Jalankan:\n\n"
                       f"`ollama create {DEFAULT_MODEL} -f Modelfile`")
        else:
            st.success("Ollama terhubung ✅")

    temperature = st.slider("Kreativitas (temperature)", 0.0, 1.2, 0.7, 0.1,
                            help="Rendah = jawaban lebih konsisten, tinggi = lebih bervariasi.")
    st.divider()
    st.caption(
        "**Model:** Qwen2.5-1.5B-Instruct + QLoRA\n\n"
        "**Data latih:** ±13 ribu resep Cookpad (Kaggle)\n\n"
        "**Deploy:** GGUF Q4_K_M via Ollama"
    )
    if st.button("🗑️ Hapus riwayat", use_container_width=True):
        st.session_state.riwayat = []

# ---------- Halaman utama ----------
st.title("🍳 Asisten Resep Masakan Indonesia")
st.write("Tulis bahan yang ada di dapurmu, nanti asisten membuatkan resep masakan rumahan lengkap dengan takaran dan langkahnya.")

if "bahan" not in st.session_state:
    st.session_state.bahan = ""
if "riwayat" not in st.session_state:
    st.session_state.riwayat = []
baru_ditambah = False

st.caption("Contoh bahan (klik untuk memakai):")
cols = st.columns(3)
for i, contoh in enumerate(CONTOH_BAHAN):
    if cols[i % 3].button(contoh, key=f"contoh_{i}", use_container_width=True):
        st.session_state.bahan = contoh

with st.form("form_resep"):
    bahan = st.text_area("Bahan yang tersedia (pisahkan dengan koma)",
                         key="bahan", height=80,
                         placeholder="misal: tempe, kecap manis, cabai rawit, bawang merah")
    kirim = st.form_submit_button("Buat Resep 🍽️", type="primary", use_container_width=True)

if kirim:
    bahan_bersih = ", ".join(b.strip() for b in bahan.replace("\n", ",").split(",") if b.strip())
    if len(bahan_bersih.split(",")) < 2:
        st.warning("Masukkan minimal 2 bahan, dipisahkan dengan koma.")
    elif models is None:
        st.error("Ollama belum berjalan. Buka aplikasi Ollama terlebih dahulu.")
    else:
        stats = {}
        st.subheader("Resep untukmu")
        try:
            with st.container(border=True):
                hasil = st.write_stream(stream_resep(model, bahan_bersih, temperature, stats))
            if stats:
                st.caption(
                    f"⏱️ Token pertama {stats.get('first_token', 0):.1f} dtk · "
                    f"total {stats.get('total', 0):.1f} dtk · "
                    f"{stats.get('tokens', 0)} token · {stats.get('tps', 0):.1f} token/dtk · model `{model}`"
                )
            st.session_state.riwayat.insert(0, {"bahan": bahan_bersih, "resep": hasil, "stats": stats})
            baru_ditambah = True
        except RuntimeError as e:
            st.error(f"{e}\n\nBuat modelnya dulu: `ollama create {DEFAULT_MODEL} -f Modelfile`")
        except requests.RequestException as e:
            st.error(f"Gagal menghubungi Ollama: {e}")

# ---------- Riwayat ----------
lama = st.session_state.riwayat[1:] if baru_ditambah else st.session_state.riwayat
if lama:
    st.divider()
    st.subheader("Riwayat")
    for item in lama:
        with st.expander(f"🥘 {item['bahan']}"):
            st.markdown(item["resep"])
