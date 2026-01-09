import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset CSV (tanpa header, numerik)",
    type=["csv"]
)

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS (ASLI – TIDAK DIUBAH)
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append(
                [sum(p[1][i] for p in cluster) / len(cluster) for i in range(dim)]
            )
    return centroids

def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

# =====================================================
# DESKRIPSI CLUSTER (ISI SESUAI CONTOH)
# =====================================================
def deskripsi_cluster(skor):
    if skor >= 0.60:
        tingkat = "Sangat Tinggi (Sangat Rentan)"
        karakteristik = [
            "Pendidikan: rendah",
            "Pekerjaan: tidak stabil",
            "Penghasilan: rendah",
            "Anggota keluarga: relatif besar",
            "Tempat tinggal: tidak layak huni"
        ]
        penyebab = [
            "Ketidakstabilan pendapatan orang tua",
            "Pendidikan orang tua rendah",
            "Tingginya beban ekonomi keluarga",
            "Anak berpotensi bekerja membantu ekonomi keluarga"
        ]
        solusi = [
            "Bantuan sosial prioritas (PKH, beasiswa)",
            "Perbaikan rumah tidak layak huni (RTLH)",
            "Intervensi terpadu sekolah–kelurahan–dinas sosial",
            "Pendampingan keluarga intensif",
            "Pemberdayaan ekonomi keluarga",
            "Konseling pendidikan"
        ]
    elif skor >= 0.40:
        tingkat = "Tinggi (Rentan)"
        karakteristik = [
            "Pendidikan: rendah",
            "Pekerjaan: tidak stabil",
            "Penghasilan: rendah",
            "Anggota keluarga: relatif besar",
            "Tempat tinggal: masih layak namun tidak optimal"
        ]
        penyebab = [
            "Ketidakstabilan pendapatan orang tua",
            "Pendidikan orang tua rendah",
            "Tingginya beban ekonomi keluarga",
            "Anak berpotensi bekerja membantu ekonomi keluarga"
        ]
        solusi = [
            "Bantuan finansial (beasiswa, subsidi sekolah)",
            "Pelatihan keterampilan orang tua",
            "Pendampingan keluarga rawan sosial ekonomi",
            "Intervensi sekolah: home visit & monitoring"
        ]
    elif skor >= 0.30:
        tingkat = "Rendah (Sedikit Lebih Baik)"
        karakteristik = [
            "Pendidikan: nilai normalisasi tinggi (pendidikan orang tua rendah)",
            "Pekerjaan: cukup stabil",
            "Penghasilan: cukup untuk kebutuhan dasar",
            "Anggota keluarga: jumlah tanggungan sedang",
            "Tempat tinggal: cukup layak"
        ]
        penyebab = [
            "Pendidikan orang tua rendah → kurang perhatian belajar anak",
            "Motivasi pendidikan keluarga belum kuat",
            "Kurangnya keterlibatan dalam kegiatan sekolah"
        ]
        solusi = [
            "Program motivasi pendidikan & bimbingan belajar",
            "Edukasi orang tua tentang pentingnya pendidikan",
            "Penguatan peran wali kelas & guru BK",
            "Akses kegiatan ekstrakurikuler"
        ]
    else:
        tingkat = "Sangat Rendah (Lebih Baik)"
        karakteristik = [
            "Pendidikan: sangat rendah (pendidikan orang tua lebih baik)",
            "Pekerjaan: relatif stabil",
            "Penghasilan: cukup & mendukung pendidikan",
            "Anggota keluarga: tanggungan sedang",
            "Tempat tinggal: cukup layak"
        ]
        penyebab = [
            "Motivasi belajar anak menurun karena lingkungan",
            "Kurangnya pengawasan pendidikan",
            "Perubahan ekonomi mendadak (misalnya PHK orang tua)"
        ]
        solusi = [
            "Monitoring berkala di sekolah",
            "Program penguatan motivasi belajar & konseling",
            "Pelibatan orang tua melalui parenting education",
            "Penguatan ketahanan keluarga & pemberdayaan masyarakat"
        ]
    return tingkat, karakteristik, penyebab, solusi

# =====================================================
# HASIL
# =====================================================
if st.session_state.locked:
    ...
