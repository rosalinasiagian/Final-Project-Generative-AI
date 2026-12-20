# Asisten Resep Masakan Indonesia
# Fine-Tuning Local LLM

Final Project Generative AI (CAK4KBB3), Universitas Telkom.

Model **Qwen2.5-1.5B-Instruct** di-fine-tune dengan **QLoRA** menggunakan resep rumahan Indonesia (Cookpad, Kaggle) agar bisa membuat resep berformat **Judul – Bahan – Cara Membuat** dari daftar bahan. Model dikonversi ke **GGUF Q4_K_M** lalu dijalankan secara lokal dengan **Ollama** dan antarmuka **Streamlit**.

## Isi Repositori

| File | Fungsi |
|---|---|
| `02_finetuning_qlora_resep.ipynb` | Notebook training QLoRA, evaluasi sebelum/sesudah, export GGUF |
| `train.jsonl`, `val.jsonl`, `test.jsonl` | Dataset hasil preprocessing (13.134 / 731 / 731 contoh) |
| `app.py`, `requirements.txt` | Aplikasi Streamlit dan dependensinya |
| `Modelfile.base` | Konfigurasi Ollama untuk model dasar (pembanding) |
| `ollama/Modelfile`, `ollama/Modelfile.base` | Konfigurasi Ollama untuk model fine-tuned (`resep-id`) dan model dasar (`resep-base`) |

File model `resep-qwen2.5-1.5b-Q4_K_M.gguf` (±986 MB) terlalu besar untuk GitHub, unduh dari Google Drive:
https://drive.google.com/drive/folders/1mwLp5buh-SPo-ZNr-GssQ9yvdraOjq71

Folder lengkap proyek (notebook, data, adapter LoRA, log & metrik):
https://drive.google.com/drive/folders/1YHNbWp62BmTNBzauCATP-PIGBXDIozbu

## Cara Menjalankan

1. Instal Ollama dari https://ollama.com/download lalu buka aplikasinya.
2. Unduh file `.gguf` dari link di atas dan simpan ke folder `ollama/`.
3. Jalankan di Terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd ollama
ollama create resep-id -f Modelfile
ollama pull qwen2.5:1.5b
ollama create resep-base -f Modelfile.base
cd ..

streamlit run app.py
```

4. Buka http://localhost:8501, masukkan bahan, lalu klik **Buat Resep**. Ganti model di sidebar ke `resep-base` untuk membandingkan dengan model sebelum fine-tuning.

## Hasil Singkat (run uji cepat, 10 contoh test)

| Metrik | Sebelum | Sesudah |
|---|---|---|
| Format lengkap | 0% | 80% |
| Cakupan bahan | 67,1% | 77,8% |
| Rata-rata jumlah langkah | 16,6 | 4,6 |
| ROUGE-L | 0,18 | 0,36 |

## Anggota Kelompok

- Jeffry Kurniawan Visnu (103012300186)
- Dzaky Renaldy (103012300407)
- Rosalina Siagian (103012300324)
- Billy Marcello (103012300196)
