Multimodal AI Fashion Search & Classifier
🚀 Project Overview
This project is a modern, end-to-end AI discovery platform designed to solve real-world e-commerce challenges in product search and categorization. It leverages a state-of-the-art foundation model (OpenAI's CLIP) to understand and connect visual data (images) and textual data (natural language).

The result is a highly intuitive user experience where users can find fashion items using descriptive text, similar images, or classify new items on-the-fly without any model retraining.

✨ Features
Text-to-Image Search: Find clothing items by describing them in natural language (e.g., "blue floral dress").

Image-to-Image Search: Upload an image to find all visually similar items in the database.

Zero-Shot Classification: Upload an image and provide a list of categories (e.g., "shirt, dress, shoe") to get an instant classification, even if the model has never seen those categories before.

🛠️ Tech Stack
Language: Python

Core Libraries: Streamlit, PyTorch, SentenceTransformers (CLIP), FAISS, Pandas, Pillow

AI Model: clip-ViT-B-32 (Foundation Model for Image-Text Embeddings)

Vector Search: Facebook AI Similarity Search (FAISS) for high-speed vector indexing and retrieval.

⚙️ How to Run Locally
Follow these steps to set up and run the project on your local machine.

Prerequisites:

Python 3.11 (64-bit)

Git

Step 1: Clone the Repository

git clone <your-repository-url>
cd <your-repository-name>

Step 2: Set Up a Virtual Environment

# For Windows
python -m venv venv
venv\Scripts\activate

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

Step 3: Install Dependencies

pip install -r requirements.txt

Step 4: Manually Prepare the Dataset

This project requires a one-time manual setup for the dataset as Kaggle requires a login to download.

Download the Dataset:

Go to this URL: Fashion Product Images (Small)

Download the archive.zip file.

Create the data Folder:

In the main project directory, create a new folder named data.

Extract the Files:

Unzip the downloaded archive.zip file.

Move the contents (images folder and styles.csv file) into the data folder you just created.

Verify the Structure:

Your final data folder should contain exactly two items: the images folder and the styles.csv file.

Step 5: Launch the Application

streamlit run recruiter_project_2025.py

The application will open in your web browser. Click the "Initialize System" button to build the search index for the first time. Enjoy!