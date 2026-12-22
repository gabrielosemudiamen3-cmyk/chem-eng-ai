import json
import os
import uuid
from datetime import datetime
import streamlit as st
from huggingface_hub import InferenceClient
from pdf_engine import PDFAnswerEngine

st.set_page_config(page_title="ChemEng AI Studio", page_icon="⚗️", layout="wide")
st.title("⚗️ Chemical Engineering & Multi-Modal AI")

# --- 1. VISITOR & USAGE TRACKER ---
STATS_FILE = "visitor_stats.json"

def load_stats():
    if os.path.exists(STATS_FILE):
        with open(STATS_FILE, "r") as f:
            return json.load(f)
    return {"total_visits": 0, "total_questions": 0, "recent_logs": []}

def save_stats(stats):
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

stats = load_stats()

# Count each new browser session once
if "visitor_id" not in st.session_state:
    st.session_state.visitor_id = str(uuid.uuid4())[:8]
    stats["total_visits"] += 1
    stats["recent_logs"].append({
        "time": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "visitor": st.session_state.visitor_id,
        "event": "Visited App"
    })
    stats["recent_logs"] = stats["recent_logs"][-50:]  # Keep last 50 events
    save_stats(stats)

# --- 2. LOAD PDF ENGINE & AI CLIENT ---
@st.cache_resource
def load_pdf_engine():
    return PDFAnswerEngine("pdfs/*.pdf")

pdf_db = load_pdf_engine()

# Reads HF_TOKEN from Hugging Face Space Secrets or local environment
hf_token = os.environ.get("HF_TOKEN", "")
client = InferenceClient(model="Qwen/Qwen2.5-7B-Instruct", token=hf_token)

# --- 3. SIDEBAR: CONTROLS & VISITOR ANALYTICS ---
with st.sidebar:
    st.header("⚙️ AI & Studio Controls")
    mode = st.radio(
        "Select Mode:",
        ["Smart ChemEng AI (PDF + LLM)", "Image Diffusion", "Video Diffusion"]
    )
    temperature = st.slider("Precision vs. Creativity", 0.1, 1.0, 0.3)

    st.divider()
    st.subheader("👥 Visitor Analytics")
    col1, col2 = st.columns(2)
    col1.metric("Total Visitors", stats["total_visits"])
    col2.metric("Questions Asked", stats["total_questions"])

    with st.expander("View Recent Visitor Activity"):
        for log in reversed(stats["recent_logs"][-15:]):
            st.caption(f"**{log['time']}** | User `{log['visitor']}`: {log['event']}")

    st.divider()
    st.caption(f"📚 Indexed Textbook Passages: **{len(pdf_db.paragraphs)}**")
    if st.button("🗑️ Clear Chat"):
        st.session_state.history = []
        st.rerun()

# --- 4. MAIN CHAT INTERFACE ---
if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask any Chemical Engineering question, calculation, or concept..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Log visitor question
    stats["total_questions"] += 1
    stats["recent_logs"].append({
        "time": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "visitor": st.session_state.visitor_id,
        "event": f"Asked: {prompt[:40]}..."
    })
    stats["recent_logs"] = stats["recent_logs"][-50:]
    save_stats(stats)

    with st.chat_message("assistant"):
        if prompt.startswith("/image") or mode == "Image Diffusion":
            clean_prompt = prompt.replace("/image", "").strip()
            reply = f"🎨 Image Diffusion mode triggered for: **{clean_prompt}**"
            st.markdown(reply)

        elif prompt.startswith("/video") or mode == "Video Diffusion":
            clean_prompt = prompt.replace("/video", "").strip()
            reply = f"🎬 Video Diffusion mode triggered for: **{clean_prompt}**"
            st.markdown(reply)

        else:
            # 1. Search your textbooks for relevant equations & facts
            passages, sources = pdf_db.get_answer(prompt, top_k=3)
            context_block = "\n\n".join(passages) if passages else "No direct textbook excerpt found."

            # 2. Ask the LLM to reason and answer accurately using textbook context
            system_prompt = (
                "You are an expert Chemical Engineering professor and engineer. "
                "Answer the user's engineering question clearly, accurately, and step-by-step. "
                "Use LaTeX formatting ($$...$$) for equations. Use the provided textbook excerpts "
                "when relevant, and supplement with rigorous engineering principles so the answer is complete."
            )
            user_message = f"Textbook Reference Excerpts:\n{context_block}\n\nStudent/Engineer Question: {prompt}"

            try:
                with st.spinner("Thinking and checking textbooks..."):
                    response = client.chat_completion(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message},
                        ],
                        max_tokens=800,
                        temperature=temperature,
                    )
                    answer = response.choices[0].message.content

                if sources:
                    unique_sources = "\n".join([f"- `{s}`" for s in set(sources)])
                    reply = f"{answer}\n\n---\n**📚 Textbook References Checked:**\n{unique_sources}"
                else:
                    reply = answer

            except Exception as e:
                reply = f"⚠️ **AI API Error:** `{e}`\n\nMake sure `HF_TOKEN` is set in your Hugging Face Space Settings -> Secrets."

            st.markdown(reply)

    st.session_state.history.append({"role": "assistant", "content": reply})
