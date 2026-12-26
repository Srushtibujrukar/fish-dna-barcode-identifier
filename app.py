
import os
import re
import joblib
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fish DNA Barcode Identifier",
    page_icon="🐟",
    layout="wide"
)

# --------------------------------------------------
# LOAD TRAINED MODEL AND VECTORIZER
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    model = joblib.load(
        os.path.join(BASE_DIR, "fish_svm_model.pkl")
    )

    vectorizer = joblib.load(
        os.path.join(BASE_DIR, "fish_vectorizer.pkl")
    )

    return model, vectorizer

model, vectorizer = load_models()

# --------------------------------------------------
# CUSTOM DESIGN AND COLOURS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F8FB;
    color: #183247;
}

h1, h2, h3 {
    color: #123B52 !important;
}

p, label, li {
    color: #29485D;
}

.result-card {
    background-color: #D9F0EC;
    border: 2px solid #249B8A;
    border-radius: 15px;
    padding: 25px;
    margin-top: 15px;
}

.result-card h2 {
    color: #123B52 !important;
    font-size: 30px;
}

.result-card p {
    color: #245C60 !important;
    font-size: 17px;
}

[data-testid="stMetricValue"] {
    color: #087F8C !important;
}

[data-testid="stMetricLabel"] {
    color: #29485D !important;
}

.stTextArea textarea {
    background-color: white !important;
    color: #183247 !important;
    border: 1px solid #A8C4D3 !important;
}

.stButton button {
    background-color: #087F8C !important;
    color: white !important;
    border-radius: 8px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #075E68 !important;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🐟 Fish DNA Barcode Identifier")

st.markdown("""
### COI DNA Barcode Classification Using Machine Learning

Identify fish species using DNA barcode sequences
and a trained 3-mer Linear Support Vector Machine (SVM).
""")

st.divider()

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Enter DNA Sequence")

st.write(
    "Paste a DNA sequence below or upload a FASTA file."
)

uploaded_file = st.file_uploader(
    "Upload FASTA file",
    type=["fasta", "fa", "txt"]
)

sequence_input = st.text_area(
    "Or paste your DNA sequence here",
    height=180,
    placeholder="Example: ATGCGTACGTAGCTAGCT..."
)

# --------------------------------------------------
# SEQUENCE PROCESSING
# --------------------------------------------------

def clean_sequence(raw_sequence):

    lines = raw_sequence.strip().splitlines()

    # Remove FASTA headers
    sequence = "".join(
        line.strip()
        for line in lines
        if not line.strip().startswith(">")
    )

    # Remove spaces and convert to uppercase
    sequence = re.sub(r"\s+", "", sequence).upper()

    return sequence


# --------------------------------------------------
# IDENTIFICATION BUTTON
# --------------------------------------------------

if st.button("🔍 Identify Fish Species", use_container_width=True):

    if uploaded_file is not None:
        raw_sequence = uploaded_file.getvalue().decode(
            "utf-8", errors="ignore"
        )

    else:
        raw_sequence = sequence_input

    sequence = clean_sequence(raw_sequence)

    if not sequence:

        st.error("Please enter a DNA sequence or upload a FASTA file.")

    elif not re.fullmatch(r"[ATGC]+", sequence):

        st.error(
            "Invalid DNA sequence! Only A, T, G and C nucleotides are allowed."
        )

    elif len(sequence) < 3:

        st.error("Please enter at least 3 nucleotides.")

    else:

        # ------------------------------------------
        # 3-MER FEATURE EXTRACTION
        # ------------------------------------------

        kmers = " ".join(
            sequence[i:i+3]
            for i in range(len(sequence)-2)
        )

        features = vectorizer.transform([kmers])

        # ------------------------------------------
        # SPECIES PREDICTION
        # ------------------------------------------

        prediction = model.predict(features)[0]

        # ------------------------------------------
        # SEQUENCE STATISTICS
        # ------------------------------------------

        length = len(sequence)

        A = sequence.count("A")
        T = sequence.count("T")
        G = sequence.count("G")
        C = sequence.count("C")

        gc_content = ((G + C) / length) * 100

        st.divider()

        st.header("Identification Result")

        st.markdown(
            f"""
            <div class="result-card">
                <h2>🐟 {prediction}</h2>
                <p><b>Predicted fish species</b></p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ------------------------------------------
        # SEQUENCE STATISTICS
        # ------------------------------------------

        st.subheader("Sequence Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Sequence Length", f"{length} bp")
        col2.metric("GC Content", f"{gc_content:.2f}%")
        col3.metric("3-mer Features", length - 2)

        st.subheader("Nucleotide Composition")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Adenine (A)", A)
        col2.metric("Thymine (T)", T)
        col3.metric("Guanine (G)", G)
        col4.metric("Cytosine (C)", C)

        st.caption(
            "Prediction is restricted to the nine species "
            "represented in the training dataset. Unknown species "
            "may be assigned to one of these classes. "
            "This model does not provide a calibrated confidence score."
        )

# --------------------------------------------------
# SUPPORTED SPECIES
# --------------------------------------------------

st.divider()

st.subheader("Supported Fish Species")

species = [
    "Catla catla",
    "Labeo rohita",
    "Pangasianodon hypophthalmus",
    "Cirrhinus mrigala",
    "Lates calcarifer",
    "Rastrelliger kanagurta",
    "Cyprinus carpio",
    "Oreochromis niloticus",
    "Sardinella longiceps"
]

col1, col2, col3 = st.columns(3)

for i, fish in enumerate(species):
    with [col1, col2, col3][i % 3]:
        st.write(f"🐟 {fish}")

st.divider()

st.caption(
    "Research Project | COI DNA Barcoding | "
    "3-mer Linear SVM | Fish Species Identification"
)
