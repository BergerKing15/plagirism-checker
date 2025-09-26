import os
from tkinter import filedialog, Tk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- choose two files interactively ---
root = Tk()
root.withdraw()  # hide tkinter root window

file_a = filedialog.askopenfilename(title="Select first text file", filetypes=[("Text files", "*.txt")])
file_b = filedialog.askopenfilename(title="Select second text file", filetypes=[("Text files", "*.txt")])

if not file_a or not file_b:
    raise SystemExit("You must select two files!")

# --- read contents ---
with open(file_a, encoding="utf-8") as f:
    text_a = f.read()
with open(file_b, encoding="utf-8") as f:
    text_b = f.read()

# --- vectorize & compute similarity ---
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform([text_a, text_b]).toarray()
sim_score = cosine_similarity([vectors[0]], [vectors[1]])[0][0]

print(f"Comparing:\n - {os.path.basename(file_a)}\n - {os.path.basename(file_b)}")
print(f"Cosine similarity: {sim_score:.4f}")