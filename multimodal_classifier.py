import streamlit as st
import numpy as np
from PIL import Image
import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
import pandas as pd

# --- Configuration ---
st.set_page_config(
    page_title="AI Fashion Search 2025",
    page_icon="🤖",
    layout="centered"
)

# --- !! CRITICAL CHANGE !! ---
# These paths now point to a simple, manually created folder structure.
# The automatic downloader has been completely removed.
DATA_DIR = "data"
IMAGE_FOLDER_PATH = os.path.join(DATA_DIR, "images")
STYLES_CSV_PATH = os.path.join(DATA_DIR, "styles.csv")
CACHE_DIR = "cache"
FAISS_INDEX_PATH = os.path.join(CACHE_DIR, "fashion_faiss.index")
IMAGE_FILES_PATH = os.path.join(CACHE_DIR, "fashion_image_files.pkl")

# --- Helper Function ---
def ensure_cache_dir_exists():
    os.makedirs(CACHE_DIR, exist_ok=True)

# --- Main Application Class ---
class FashionSearchSystem:
    def __init__(self, model_name='clip-ViT-B-32'):
        self.model = None
        self.device = 'cpu'
        self.model_name = model_name
        self.image_files = []
        self.index = None

    def load_model(self):
        if self.model is None:
            with st.spinner(f"Loading AI model ({self.model_name})... This is a one-time setup."):
                self.model = SentenceTransformer(self.model_name, device=self.device)
            st.success("AI model loaded.")

    def initialize_system(self):
        ensure_cache_dir_exists()

        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(IMAGE_FILES_PATH):
            st.info("Loading pre-computed data from cache...")
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            with open(IMAGE_FILES_PATH, "rb") as f:
                self.image_files = pickle.load(f)
            self.load_model()
            st.success("System loaded successfully from cache.")
            return True

        st.info("First-time setup: Creating image index...")
        if not os.path.exists(IMAGE_FOLDER_PATH) or not os.path.exists(STYLES_CSV_PATH):
            st.error(f"Error: Dataset not found! Please ensure the `data` folder contains the `images` subfolder and the `styles.csv` file.")
            return False

        self.load_model()
        
        try:
            df = pd.read_csv(STYLES_CSV_PATH, on_bad_lines='skip')
            image_id_set = {f"{img_id}.jpg" for img_id in df['id']}
        except Exception as e:
            st.error(f"Error reading `styles.csv`: {e}")
            return False

        all_files_in_dir = os.listdir(IMAGE_FOLDER_PATH)
        self.image_files = [os.path.join(IMAGE_FOLDER_PATH, f) for f in all_files_in_dir if f in image_id_set]

        if not self.image_files:
            st.error("No valid images found matching the CSV file.")
            return False
            
        with st.spinner(f"Creating search index for {len(self.image_files)} images... Please wait."):
            embeddings = self.model.encode(
                [Image.open(filepath) for filepath in self.image_files],
                batch_size=32,
                convert_to_tensor=True,
                show_progress_bar=True
            )
            embeddings_np = embeddings.cpu().numpy()
            faiss.normalize_L2(embeddings_np)
            
            embedding_dim = embeddings_np.shape[1]
            self.index = faiss.IndexFlatIP(embedding_dim)
            self.index.add(embeddings_np)

            faiss.write_index(self.index, FAISS_INDEX_PATH)
            with open(IMAGE_FILES_PATH, "wb") as f:
                pickle.dump(self.image_files, f)

        st.success("System is ready!")
        return True

    def search_by_text(self, query_text, k=8):
        query_embedding = self.model.encode([query_text]).flatten()
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        _, indices = self.index.search(np.array([query_embedding], dtype=np.float32), k)
        return [self.image_files[i] for i in indices[0]]

    def search_by_image(self, image_file, k=8):
        pil_image = Image.open(image_file)
        query_embedding = self.model.encode(pil_image).flatten()
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        _, indices = self.index.search(np.array([query_embedding], dtype=np.float32), k)
        return [self.image_files[i] for i in indices[0]]

    def classify_zero_shot(self, image_file, labels):
        pil_image = Image.open(image_file)
        image_embedding = self.model.encode(pil_image)
        text_embeddings = self.model.encode(labels)
        from sentence_transformers.util import cos_sim
        similarities = cos_sim(image_embedding, text_embeddings)
        return sorted(zip(labels, similarities[0]), key=lambda x: x[1], reverse=True)

# --- Streamlit UI ---
if 'system_ready' not in st.session_state:
    st.session_state.system_ready = False
if 'search_system' not in st.session_state:
    st.session_state.search_system = FashionSearchSystem()

st.title("🤖 Multimodal AI Fashion Search & Classifier")
st.write("A simplified, robust AI system for semantic search and on-the-fly classification.")

if not st.session_state.system_ready:
    st.markdown("---")
    st.subheader("System Initialization")
    if st.button("🚀 Initialize System"):
        if st.session_state.search_system.initialize_system():
            st.session_state.system_ready = True
            st.rerun()
else:
    st.sidebar.success("System is initialized and ready.")
    feature = st.sidebar.radio("Features:", ("Text-to-Image Search", "Image-to-Image Search", "Zero-Shot Classification"))
    st.markdown("---")
    search_system = st.session_state.search_system
    
    if feature == "Text-to-Image Search":
        st.header("Text-to-Image Search")
        text_query = st.text_input("Enter a description (e.g., 'blue floral dress'):")
        if text_query:
            results = search_system.search_by_text(text_query)
            st.image(results, width=150)

    elif feature == "Image-to-Image Search":
        st.header("Image-to-Image Search")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        if uploaded_file:
            st.image(uploaded_file, caption="Your Uploaded Image", width=300)
            if st.button("Find Similar Images"):
                results = search_system.search_by_image(uploaded_file)
                st.image(results, width=150)

    elif feature == "Zero-Shot Classification":
        st.header("Zero-Shot Classification")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
        if uploaded_file:
            st.image(uploaded_file, caption="Your Uploaded Image", width=300)
            label_text = st.text_input("Enter classification labels (e.g., shirt, dress, shoes):")
            if label_text:
                labels = [label.strip() for label in label_text.split(',')]
                if st.button("Classify Image"):
                    results = search_system.classify_zero_shot(uploaded_file, labels)
                    st.subheader("Classification Probabilities:")
                    for label, score in results:
                        st.write(f"- **{label}:** {score:.2%}")

