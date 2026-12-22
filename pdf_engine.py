import glob
import os
import pickle
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class PDFAnswerEngine:
    def __init__(self, pdf_folder="pdfs/*.pdf", cache_file="pdf_index_v2.pkl"):
        self.paragraphs = []
        self.sources = []
        current_files = sorted(glob.glob(pdf_folder))
        
        # Load cached index instantly if PDFs haven't changed
        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                saved = pickle.load(f)
            if saved.get("files") == current_files:
                self.paragraphs = saved["paragraphs"]
                self.sources = saved["sources"]
                self.vectorizer = saved["vectorizer"]
                self.tfidf_matrix = saved["tfidf_matrix"]
                return

        # Build rich paragraph-level index
        for file_path in current_files:
            try:
                reader = PdfReader(file_path)
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    # Clean extra spaces while keeping paragraph breaks
                    lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 3]
                    full_page = " ".join(lines)
                    
                    # Split into substantial ~700-character blocks with overlap
                    step = 550
                    chunk_size = 750
                    for i in range(0, len(full_page), step):
                        chunk = full_page[i:i+chunk_size].strip()
                        # Filter out noisy table-of-contents or quiz lines
                        if len(chunk) > 150 and chunk.count("....") < 2:
                            self.paragraphs.append(chunk)
                            self.sources.append(f"{os.path.basename(file_path)} (Page {page_num + 1})")
            except Exception as e:
                print(f"Skipped {file_path}: {e}")
                        
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),  # Matches exact phrases like "chemical engineering"
            max_features=80000
        )
        if self.paragraphs:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.paragraphs)
            with open(cache_file, "wb") as f:
                pickle.dump({
                    "files": current_files,
                    "paragraphs": self.paragraphs,
                    "sources": self.sources,
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix
                }, f)

    def get_answer(self, question, top_k=3):
        if not self.paragraphs:
            return [], []
            
        # Clean question filler words so search focuses on the actual topic
        clean_q = re.sub(
            r'\b(what is|meaning of|define|definition of|explain|tell me about|the)\b',
            '',
            question.lower()
        ).strip()
        
        is_definition_query = any(w in question.lower() for w in ["what is", "meaning", "define", "definition"])
        search_query = clean_q if clean_q else question

        q_vec = self.vectorizer.transform([search_query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        
        # Grab top 15 candidates and re-rank them for quality
        candidate_indices = scores.argsort()[-15:][::-1]
        ranked = []
        
        for idx in candidate_indices:
            score = scores[idx]
            if score < 0.08:
                continue
            text = self.paragraphs[idx]
            text_lower = text.lower()
            
            # Boost passages that contain actual definitions/explanations
            if is_definition_query:
                if any(phrase in text_lower for phrase in [f"{clean_q} is", "is defined as", "is a branch", "refers to", "deals with", "is the application"]):
                    score += 0.25
            
            # Penalize exam questions or bibliographies
            if "?" in text or "all rights reserved" in text_lower or "isbn" in text_lower:
                score -= 0.15
                
            ranked.append((score, text, self.sources[idx]))
            
        ranked.sort(key=lambda x: x[0], reverse=True)
        top_results = ranked[:top_k]
        
        return [r[1] for r in top_results], [r[2] for r in top_results]

    def export_training_text(self, output_file="pdf_train_data.txt"):
        with open(output_file, "w", encoding="utf-8") as f:
            for p in self.paragraphs:
                f.write(p + "\n\n")
        return output_file
