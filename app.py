
import streamlit as st
import joblib
import re

BASE = "/content/drive/MyDrive/DNA_Barcode_Project/models"

model = joblib.load(BASE + "/fish_svm_model.pkl")
vectorizer = joblib.load(BASE + "/fish_vectorizer.pkl")

st.set_page_config(
    page_title="Fish DNA Barcode Identifier",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F8FB;
    color: #183247;
}

/* Main headings */
h1, h2, h3 {
    color: #123B52 !important;
}

/* Normal text */
p, label, span, li {
    color: #29485D;
}

/* Identification result box */
.result {
    padding: 25px;
    border-radius: 14px;
    background-color: #D9F0EC !important;
    border: 2px solid #249B8A;
}

/* Predicted species name */
.result h2 {
    color: #123B52 !important;
    font-size: 30px;
}

/* Result description */
.result p {
    color: #245C60 !important;
    font-size: 16px;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #087F8C !important;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #29485D !important;
}

/* Input box */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #183247 !important;
    border: 1px solid #A8C4D3 !important;
}

/* Upload section */
[data-testid="stFileUploader"] {
    background-color: #EAF2F7;
    border-radius: 10px;
    padding: 10px;
}

/* Buttons */
.stButton button {
    background-color: #087F8C !important;
    color: white !important;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #075E68 !important;
    color: white !important;
}

/* Expanders */
.streamlit-expanderHeader {
    color: #123B52 !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🧬 Fish DNA Barcode Species Identifier</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">COI-based fish species classification using '
    'a 3-mer Linear Support Vector Machine</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("DNA Sequence Input")

sequence_input = st.text_area(
    "Paste your COI DNA sequence",
    height=180,
    placeholder="Enter DNA sequence using A, T, G and C..."
)

uploaded_file = st.file_uploader(
    "Or upload a FASTA file",
    type=["fasta", "fa", "txt"]
)

if st.button("Identify Fish Species", type="primary"):

    sequence = sequence_input

    if uploaded_file is not None:
        content = uploaded_file.getvalue().decode("utf-8")
        sequence = "".join(
            line.strip()
            for line in content.splitlines()
            if not line.startswith(">")
        )

    sequence = re.sub(r"\s+", "", sequence).upper()

    if not sequence:
        st.error("Please enter or upload a DNA sequence.")

    elif not re.fullmatch(r"[ATGC]+", sequence):
        st.error("Invalid DNA sequence. Only A, T, G and C are accepted.")

    elif len(sequence) < 3:
        st.error("Sequence must contain at least 3 bases.")

    else:
        gc_content = (
            (sequence.count("G") + sequence.count("C"))
            / len(sequence)
        ) * 100

        a = sequence.count("A")
        t = sequence.count("T")
        g = sequence.count("G")
        c = sequence.count("C")

        kmers = " ".join(
            sequence[i:i+3]
            for i in range(len(sequence)-2)
        )

        features = vectorizer.transform([kmers])
        prediction = model.predict(features)[0]

        st.divider()
        st.subheader("Identification Result")

        st.markdown(
            f'<div class="result"><h2>🐟 {prediction}</h2>'
            '<p>Predicted fish species</p></div>',
            unsafe_allow_html=True
        )

        st.subheader("Sequence Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Sequence Length", f"{len(sequence)} bp")
        col2.metric("GC Content", f"{gc_content:.2f}%")
        col3.metric("3-mer Features", f"{len(sequence)-2}")

        st.write("**Nucleotide composition**")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Adenine (A)", a)
        col2.metric("Thymine (T)", t)
        col3.metric("Guanine (G)", g)
        col4.metric("Cytosine (C)", c)

        st.caption(
            "Prediction is restricted to the nine species in the "
            "training dataset. Unknown species may be assigned to "
            "one of these classes. This model does not provide "
            "a calibrated confidence score."
        )

st.divider()

st.subheader("Supported Fish Species")

species = [
    "Catla catla",
    "Cirrhinus mrigala",
    "Cyprinus carpio",
    "Labeo rohita",
    "Lates calcarifer",
    "Oreochromis niloticus",
    "Pangasianodon hypophthalmus",
    "Rastrelliger kanagurta",
    "Sardinella longiceps"
]

col1, col2, col3 = st.columns(3)

for i, name in enumerate(species):
    [col1, col2, col3][i % 3].markdown(f"• {name}")

st.divider()

with st.expander("How does this application work?"):
    st.write("""
    1. A COI DNA barcode sequence is entered or uploaded.
    2. The sequence is converted into overlapping 3-mer features.
    3. The features are transformed using the trained CountVectorizer.
    4. A Linear Support Vector Machine predicts the species.
    5. The application displays the predicted species and sequence statistics.
    """)

st.caption(
    "Biotechnology Research Project | COI DNA Barcoding | "
    "3-mer Linear SVM | 450 reference sequences | 9 species"
)
