"""
Modul SKATER (Spatial 'K'luster Analysis by Tree Edge Removal)
---------------------------------------------------------------
Dipakai sebagai halaman/modul di aplikasi kelompok:

    from skater_module import render_skater_module
    render_skater_module()          # panggil di halaman "Unsupervised > SKATER"

Input  : CSV dengan kolom koordinat (lat, lon) + kolom atribut numerik.
Output : label klaster, metrik evaluasi, visualisasi, CSV hasil.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

MAX_MB, MAX_ROWS, MAX_COLS = 5, 5000, 30


# =============================================================================
# 1. ALGORITMA SKATER
# =============================================================================
def build_knn_edges(coords, k, geographic):
    """Langkah 1: graf tetangga. Tiap titik dihubungkan ke k tetangga terdekat."""
    n = len(coords)
    k = max(1, min(k, n - 1))
    if geographic:  # koordinat [lat, lon] derajat -> jarak haversine
        pts = np.radians(coords)
        nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="haversine").fit(pts)
        _, idx = nn.kneighbors(pts)
    else:
        nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(coords)
        _, idx = nn.kneighbors(coords)
    edges = set()
    for i in range(n):
        for j in [int(j) for j in idx[i] if int(j) != i][:k]:
            edges.add((min(i, j), max(i, j)))
    return edges


def connect_components(edges, coords):
    """Jika graf terpecah jadi beberapa 'pulau', sambungkan lewat pasangan titik terdekat."""
    n, added = len(coords), 0
    while True:
        e = np.array(list(edges))
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        n_comp, lab = connected_components(g, directed=False)
        if n_comp == 1:
            return edges, added
        main = lab == lab[0]
        a_idx, b_idx = np.where(main)[0], np.where(~main)[0]
        d, j = cKDTree(coords[b_idx]).query(coords[a_idx])
        best = int(np.argmin(d))
        a, b = int(a_idx[best]), int(b_idx[j[best]])
        edges.add((min(a, b), max(a, b)))
        added += 1


def _traverse(start, adj):
    order, parent, stack = [], {start: -1}, [start]
    while stack:
        v = stack.pop()
        order.append(v)
        for u in adj[v]:
            if u != parent[v]:
                parent[u] = v
                stack.append(u)
    return order, parent


def _best_split(order, parent, X, min_size, criterion="ssd"):
    """Pada satu pohon, cari tepi yang jika dipotong paling menurunkan biaya heterogenitas.
    criterion = "ssd"  : jumlah kuadrat simpangan terhadap rata-rata (Assuncao et al., 2006)
    criterion = "dist" : jumlah jarak Euclidean ke centroid, tanpa dikuadratkan (setara skater() di R/spdep)"""
    m = len(order)
    if m < 2 * min_size or m < 2:
        return None
    nodes = np.array(order)
    Xn = X[nodes]
    pos = {v: i for i, v in enumerate(order)}
    par = np.array([pos[parent[v]] if parent[v] >= 0 else -1 for v in order])
    cnt, s, ss = np.ones(m), Xn.copy(), (Xn ** 2).sum(axis=1)
    for i in range(m - 1, 0, -1):  # akumulasi dari daun ke akar -> statistik tiap sub-pohon
        p = par[i]
        cnt[p] += cnt[i]
        s[p] += s[i]
        ss[p] += ss[i]
    N, S, SS = cnt[0], s[0], ss[0]
    n_c = N - cnt[1:]
    valid = (cnt[1:] >= min_size) & (n_c >= min_size)
    if not valid.any():
        return None
    if criterion == "dist":
        # subpohon = potongan kontinu pada urutan preorder -> bisa diiris langsung
        def dsum(P):
            return np.linalg.norm(P - P.mean(axis=0), axis=1).sum()
        total = dsum(Xn)
        gain = np.full(m - 1, -np.inf)
        for i in np.where(valid)[0] + 1:
            sz = int(cnt[i])
            gain[i - 1] = total - dsum(Xn[i:i + sz]) - dsum(np.concatenate((Xn[:i], Xn[i + sz:])))
    else:
        total = SS - S @ S / N
        sub = ss[1:] - (s[1:] ** 2).sum(axis=1) / cnt[1:]
        comp = (SS - ss[1:]) - ((S - s[1:]) ** 2).sum(axis=1) / n_c
        gain = total - sub - comp
    j = int(np.argmax(np.where(valid, gain, -np.inf)))
    v = int(nodes[j + 1])
    return float(gain[j]), v, int(parent[v])


def skater(X, coords, n_clusters, k_neighbors=5, min_size=1, geographic=True, criterion="ssd", edges=None):
    """
    X       : atribut terstandardisasi (n x d)
    coords  : [lat, lon] (n x 2)
    criterion: "ssd" atau "dist" (lihat _best_split); edges: set tepi (i, j) opsional (mis. dari Queen)
    Return  : labels, history (label untuk k=1..n_clusters), n_bridge, mst_edges (m x 2)
    """
    n = len(X)
    edges = build_knn_edges(coords, k_neighbors, geographic) if edges is None else set(edges)
    edges, n_bridge = connect_components(edges, coords)
    ea = np.array(list(edges))
    w = np.linalg.norm(X[ea[:, 0]] - X[ea[:, 1]], axis=1) + 1e-9  # bobot = beda atribut
    g = coo_matrix((w, (ea[:, 0], ea[:, 1])), shape=(n, n)).tocsr()
    mst = minimum_spanning_tree(g).tocoo()                           # Langkah 3: MST
    mst_edges = np.column_stack([mst.row, mst.col])
    adj = [set() for _ in range(n)]
    for a, b in mst_edges:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))

    labels = np.zeros(n, dtype=int)
    history = [labels.copy()]
    order, parent = _traverse(0, adj)
    cands = {0: _best_split(order, parent, X, min_size, criterion)}
    next_id = 1
    for _ in range(n_clusters - 1):                                  # Langkah 4: potong tepi
        valid = {t: c for t, c in cands.items() if c is not None}
        if not valid:
            break
        t = max(valid, key=lambda key: valid[key][0])
        _, v, p = valid[t]
        adj[v].discard(p)
        adj[p].discard(v)
        o1, p1 = _traverse(p, adj)
        o2, p2 = _traverse(v, adj)
        labels[o2] = next_id
        cands[t] = _best_split(o1, p1, X, min_size, criterion)
        cands[next_id] = _best_split(o2, p2, X, min_size, criterion)
        next_id += 1
        history.append(labels.copy())
    return labels, history, n_bridge, mst_edges


def cluster_metrics(X, labels):
    if len(set(labels)) < 2:
        return None
    sample = 2000 if len(X) > 2000 else None
    return {
        "Silhouette Score": silhouette_score(X, labels, sample_size=sample, random_state=42),
        "Davies-Bouldin Index": davies_bouldin_score(X, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X, labels),
    }


# =============================================================================
# 2. TAMPILAN STREAMLIT
# =============================================================================
def _load_data():
    """Pakai dataset dari session_state['df'] jika sudah di-upload di halaman Upload Data;
    kalau tidak ada, sediakan uploader sendiri (mode uji coba modul)."""
    df = st.session_state.get("df")
    if df is not None:
        st.caption(f"Memakai dataset dari halaman Upload Data ({len(df):,} baris x {df.shape[1]} kolom).")
        return df
    up = st.file_uploader(f"Unggah file CSV (maksimal {MAX_MB} MB)", type=["csv"], key="skater_upload")
    if up is None:
        st.info("Silakan upload CSV yang berisi kolom latitude, longitude, dan atribut numerik.")
        return None
    if up.size > MAX_MB * 1024 * 1024:
        st.error(f"Ukuran file melebihi {MAX_MB} MB.")
        return None
    try:
        df = pd.read_csv(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Gagal membaca CSV: {e}")
        return None
    if len(df) > MAX_ROWS or df.shape[1] > MAX_COLS:
        st.error(f"Dataset melebihi batas ({MAX_ROWS:,} baris / {MAX_COLS} kolom).")
        return None
    return df


def _mst_trace(coords, mst_edges):
    xs, ys = [], []
    for a, b in mst_edges:
        xs += [coords[a, 1], coords[b, 1], None]
        ys += [coords[a, 0], coords[b, 0], None]
    return go.Scattergl(x=xs, y=ys, mode="lines", line=dict(width=0.6, color="rgba(120,120,120,0.5)"),
                        name="Tepi MST", hoverinfo="skip")


def _mst_map_trace(coords, mst_edges):
    lats, lons = [], []
    for a, b in mst_edges:
        lats += [coords[a, 0], coords[b, 0], None]
        lons += [coords[a, 1], coords[b, 1], None]
    return go.Scattermap(lat=lats, lon=lons, mode="lines", line=dict(width=1, color="rgba(60,60,60,0.6)"),
                         name="Tepi MST", hoverinfo="skip")


def _basemap_figure(res, out, base_style, point_size, show_mst):
    lat, lon = res["lat"], res["lon"]
    span = max(out[lat].max() - out[lat].min(),
               (out[lon].max() - out[lon].min()) * np.cos(np.radians(out[lat].mean())), 1e-3)
    zoom = float(np.clip(np.log2(492 / span) - 0.3, 1, 15))
    fig = px.scatter_map(
        out, lat=lat, lon=lon, color=out["Cluster"].astype(str).rename("Cluster"),
        hover_data={f: True for f in res["feats"]}, zoom=zoom, map_style=base_style,
        center=dict(lat=float(out[lat].mean()), lon=float(out[lon].mean())),
        title="Peta Sebaran Klaster Spasial", category_orders={"Cluster": sorted(out["Cluster"].astype(str).unique())},
    )
    fig.update_traces(marker=dict(size=point_size, opacity=0.85))
    if show_mst:
        fig.add_trace(_mst_map_trace(res["coords"], res["mst_edges"]))
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=560, legend_title_text="Cluster")
    return fig


def render_skater_module():
    st.title("Spatial Clustering dengan Algoritma SKATER")
    st.write("Pengelompokan wilayah berdasarkan karakteristik numerik dengan mempertimbangkan hubungan ketetanggaan.")
    st.info("Format CSV: kolom latitude dan longitude (koordinat), serta minimal satu variabel numerik sebagai atribut. "
            "Hubungan ketetanggaan antar wilayah dibentuk otomatis dari koordinat, jadi tidak perlu kolom daftar tetangga.")
    _render_body()
    st.caption("Metode: SKATER (Spatial 'K'luster Analysis by Tree Edge Removal).")


def _render_body():
    st.header("1. Unggah Dataset")
    df = _load_data()
    if df is None:
        return
    st.success(f"Dataset berhasil dimuat: {len(df):,} baris x {df.shape[1]} kolom.")
    st.dataframe(df.head(), width="stretch")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(num_cols) < 3:
        st.error("SKATER butuh minimal 3 kolom numerik (latitude, longitude, dan minimal 1 atribut).")
        return

    st.header("2. Pemilihan Variabel")
    c1, c2 = st.columns(2)
    lat = c1.selectbox("Koordinat Y (Latitude)", num_cols,
                       index=next((i for i, c in enumerate(num_cols) if "lat" in c.lower()), 0))
    lon = c2.selectbox("Koordinat X (Longitude)", num_cols,
                       index=next((i for i, c in enumerate(num_cols) if "lon" in c.lower() or "lng" in c.lower()), 1))
    attr_opts = [c for c in num_cols if c not in (lat, lon)]

    def _looks_like_id(c):
        name = c.lower().replace("_", "")
        is_int_unique = pd.api.types.is_integer_dtype(df[c]) and df[c].is_unique
        return name in ("id", "no", "kode", "code", "polyid", "fid", "index") or name.endswith("id") or is_int_unique

    default_attr = [c for c in attr_opts if not _looks_like_id(c)][:3]
    feats = st.multiselect("Atribut yang dikelompokkan (jangan pilih kolom ID)", attr_opts, default=default_attr)

    st.header("3. Pengaturan Parameter")
    p1, p2, p3 = st.columns(3)
    k = p1.number_input("Jumlah klaster (k)", 2, 20, 4)
    knn = p2.number_input("Jumlah tetangga graf (KNN)", 2, 20, 5,
                          help="Makin besar, graf makin rapat dan jarang terpecah.")
    min_size = p3.number_input("Ukuran minimum klaster", 1, 100, 1,
                               help="1 = SKATER murni (klaster boleh sekecil apa pun, seperti hasil R). "
                                    "Naikkan (mis. 5) untuk mencegah klaster yang hanya berisi 1-2 titik.")
    geographic = st.checkbox("Koordinat dalam derajat (pakai jarak haversine)", value=True,
                             help="Matikan jika koordinat berupa meter / UTM / kolom x-y biasa.")
    crit_label = st.selectbox(
        "Kriteria pemotongan edge",
        ["SSD: jumlah kuadrat simpangan (Assuncao et al., 2006)",
         "Jarak ke centroid, tanpa kuadrat (setara skater() di R / spdep)"],
        help="Pilihan kedua dipakai jika hasil ingin dibandingkan dengan fungsi skater() di R.")
    criterion = "ssd" if crit_label.startswith("SSD") else "dist"
    src = st.radio("Sumber hubungan ketetanggaan",
                   ["Dibentuk otomatis dari koordinat (KNN)", "Dari kolom daftar tetangga di CSV"], horizontal=True)
    id_col = nb_col = None
    if src.startswith("Dari kolom"):
        n1, n2 = st.columns(2)
        id_col = n1.selectbox("Kolom ID wilayah", list(df.columns))
        nb_col = n2.selectbox("Kolom daftar tetangga (ID dipisah ;)", [c for c in df.columns if c != id_col])

    if st.button("Jalankan Analisis SKATER", type="primary"):
        if not feats:
            st.error("Pilih minimal satu atribut.")
            return
        if lat == lon:
            st.error("Latitude dan longitude harus kolom yang berbeda.")
            return
        sub = df[[lat, lon] + feats].dropna()
        if len(sub) < 10:
            st.error("Data terlalu sedikit setelah menghapus missing value.")
            return
        if geographic and not (sub[lat].between(-90, 90).all() and sub[lon].between(-180, 180).all()):
            st.error("Nilai koordinat di luar rentang derajat. Matikan opsi haversine jika bukan lat/lon.")
            return
        X = StandardScaler().fit_transform(sub[feats].values)
        coords = sub[[lat, lon]].values.astype(float)
        edges = None
        if id_col is not None:
            pos = {str(v).strip(): i for i, v in enumerate(df.loc[sub.index, id_col])}
            edges = set()
            for i, cell in enumerate(df.loc[sub.index, nb_col]):
                if pd.isna(cell):
                    continue
                for tok in str(cell).replace(",", ";").split(";"):
                    tok = tok.strip()
                    if tok.endswith(".0"):
                        tok = tok[:-2]
                    j = pos.get(tok)
                    if j is not None and j != i:
                        edges.add((min(i, j), max(i, j)))
            if not edges:
                st.error("Tidak ada hubungan tetangga yang terbaca. Cek kolom ID dan kolom daftar tetangga.")
                return
        with st.spinner("Menjalankan SKATER..."):
            labels, history, n_bridge, mst_edges = skater(X, coords, int(k), int(knn), int(min_size), geographic,
                                                           criterion, edges)
            sil_rows = []
            for i, lb in enumerate(history, start=1):
                if i >= 2 and len(set(lb)) >= 2:
                    sample = 2000 if len(lb) > 2000 else None
                    sil_rows.append((i, silhouette_score(X, lb, sample_size=sample, random_state=42)))
        out = sub.copy()
        out["Cluster"] = labels
        prof = out.groupby("Cluster")[feats].mean().round(3)
        prof.insert(0, "Jumlah", out.groupby("Cluster").size())
        st.session_state["skater_result"] = dict(
            out=out, X=X, coords=coords, mst_edges=mst_edges, lat=lat, lon=lon, feats=feats,
            metrics=cluster_metrics(X, labels), n_bridge=n_bridge, dropped=len(df) - len(sub),
            k_req=int(k), min_size=int(min_size), profile=prof, geographic=geographic,
            sil_k=pd.DataFrame(sil_rows, columns=["k", "Silhouette"]).set_index("k") if sil_rows else None,
        )
        # hasil juga dipublikasikan agar bisa dibaca halaman Results kelompok
        st.session_state["unsup_result_skater"] = out

    res = st.session_state.get("skater_result")
    if res is None:
        return

    out = res["out"]
    n_cl = out["Cluster"].nunique()
    st.header("4. Hasil dan Evaluasi Klaster")
    if res["dropped"]:
        st.caption(f"{res['dropped']} baris dengan missing value dikeluarkan dari analisis.")
    if res["n_bridge"]:
        st.warning(f"Graf tetangga sempat terpecah. {res['n_bridge']} tepi penghubung ditambahkan otomatis. "
                   "Naikkan nilai KNN untuk mengurangi hal ini.")
    if n_cl < res["k_req"]:
        st.warning(f"Hanya terbentuk {n_cl} dari {res['k_req']} klaster karena batas ukuran minimum klaster.")
    m = st.columns(4)
    m[0].metric("Jumlah Klaster", n_cl)
    m[1].metric("Jumlah Observasi", f"{len(out):,}")
    met = res["metrics"]
    m[2].metric("Silhouette Score", f"{met['Silhouette Score']:.4f}" if met else "N/A")
    m[3].metric("Davies-Bouldin Index", f"{met['Davies-Bouldin Index']:.4f}" if met else "N/A")
    if met:
        st.caption(f"Calinski-Harabasz: {met['Calinski-Harabasz']:.2f}. Silhouette & CH: makin tinggi makin baik. "
                   "Davies-Bouldin: makin rendah makin baik. SKATER tidak punya noise, semua titik masuk klaster.")

    st.header("5. Visualisasi Hasil")
    tab1, tab2, tab3 = st.tabs(["Peta Sebaran Klaster", "Memilih Jumlah Klaster (k)", "Profil Klaster"])
    with tab1:
        show_mst = st.checkbox("Tampilkan graf MST (garis penghubung)", value=False)
        can_map = res["geographic"] and out[res["lat"]].between(-90, 90).all() and out[res["lon"]].between(-180, 180).all()
        if can_map:
            m1, m2 = st.columns(2)
            style_name = m1.selectbox("Gaya peta dasar", ["OpenStreetMap", "Terang (Carto)", "Gelap (Carto)"])
            point_size = m2.slider("Ukuran titik", 4, 20, 9)
            base_style = {"OpenStreetMap": "open-street-map", "Terang (Carto)": "carto-positron",
                          "Gelap (Carto)": "carto-darkmatter"}[style_name]
            fig = _basemap_figure(res, out, base_style, point_size, show_mst)
        else:
            st.caption("Peta dasar hanya tersedia untuk koordinat derajat (lat/lon). Ditampilkan sebagai plot sebar X-Y.")
            fig = px.scatter(out, x=res["lon"], y=res["lat"], color=out["Cluster"].astype(str),
                             labels={"color": "Cluster"}, title="Sebaran Klaster Spasial")
            if show_mst:
                fig.add_trace(_mst_trace(res["coords"], res["mst_edges"]))
        st.plotly_chart(fig, width="stretch")
    with tab2:
        if res["sil_k"] is not None:
            st.write("Silhouette tiap jumlah klaster hasil pemotongan bertahap (k terbaik = puncak tertinggi):")
            st.line_chart(res["sil_k"])
        else:
            st.info("Belum cukup klaster untuk dihitung.")
    with tab3:
        st.write("Rata-rata atribut tiap klaster (nilai asli):")
        st.dataframe(res["profile"], width="stretch")
        long = res["profile"].drop(columns="Jumlah").reset_index().melt("Cluster", var_name="Atribut", value_name="Rata-rata")
        long["Cluster"] = long["Cluster"].astype(str)
        st.plotly_chart(px.bar(long, x="Atribut", y="Rata-rata", color="Cluster", barmode="group"), width="stretch")

    st.write("Keanggotaan klaster:")
    st.dataframe(out, width="stretch")
    st.download_button("Unduh Hasil Klaster (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "hasil_skater.csv", "text/csv")
