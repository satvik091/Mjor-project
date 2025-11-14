"""
app.py - Streamlit prototype: LeetCode + GitHub RAG using GROQ LLM
Features:
- Input GitHub username and LeetCode username (public)
- Fetch public GitHub repos and README (best-effort)
- Fetch LeetCode public profile & recent submissions (best-effort GraphQL)
- Build local embeddings (sentence-transformers) and store in FAISS (in-memory)
- Retrieval of top-K chunks + call GROQ LLM for explanation / recommendations
Notes:
- Set GROQ_API_KEY env var or paste into the UI.
- Optionally set GITHUB_TOKEN env var (or paste into UI) to raise GitHub rate limits.
"""

import os
import json
import time
from typing import List, Tuple

import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import requests
from requests.exceptions import RequestException

# -----------------------------
# Config
# -----------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # local, small, fast
EMBED_DIM = 384  # embedding dim for the model above

# Default endpoints / env
GROQ_API_URL = os.environ.get("GROQ_API_URL", "https://api.groq.ai/v1")
GROQ_API_KEY_ENV = os.environ.get("GROQ_API_KEY", "")
GITHUB_TOKEN_ENV = os.environ.get("GITHUB_TOKEN", "")

# -----------------------------
# Vector index wrapper
# -----------------------------
class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        # HNSW index for ANN search
        self.index = faiss.IndexHNSWFlat(dim, 32)
        self.metadatas = []  # list of metadata dicts aligned with vectors

    def add(self, vectors: np.ndarray, metadatas: List[dict]):
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        self.index.add(vectors.astype("float32"))
        self.metadatas.extend(metadatas)

    def search(self, qvec: np.ndarray, k: int = 5) -> List[Tuple[dict, float]]:
        if qvec.ndim == 1:
            qvec = qvec.reshape(1, -1)
        D, I = self.index.search(qvec.astype("float32"), k)
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            results.append((self.metadatas[idx], float(dist)))
        return results

# -----------------------------
# Embedding helpers (cached)
# -----------------------------
@st.cache_resource
def load_embedder(model_name=EMBED_MODEL_NAME):
    return SentenceTransformer(model_name)

@st.cache_data
def embed_texts(_model, texts: List[str]) -> np.ndarray:
    # Defensive: replace None and trim long texts for encoder stability
    safe_texts = [(t if t is not None else "")[:8000] for t in texts]
    return _model.encode(safe_texts, convert_to_numpy=True, show_progress_bar=False)


# -----------------------------
# GROQ LLM wrapper
# -----------------------------
def call_groq_llm(prompt: str, max_tokens: int = 512, temperature: float = 0.2, api_key_override: str = None) -> str:
    api_key = api_key_override or GROQ_API_KEY_ENV
    if not api_key:
        return "[GROQ API key not set. Set GROQ_API_KEY env var or paste in the UI.]"

    url = GROQ_API_URL.rstrip("/") + "/models/groq-1.0/generate"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "input": prompt,
        "max_output_tokens": max_tokens,
        "temperature": temperature,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # Attempt to extract text from common shapes
        # (actual GROQ response shape may differ; adapt if needed)
        if isinstance(data, dict):
            if "output" in data and isinstance(data["output"], list):
                # Join items if list
                return "\n".join([str(x) for x in data["output"]])
            if "text" in data:
                return data["text"]
            # fallback to pretty JSON
            return json.dumps(data, indent=2)
        return str(data)
    except Exception as e:
        return f"[GROQ call failed: {e}]"

# -----------------------------
# Text chunking
# -----------------------------
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
    if not text:
        return []
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

# -----------------------------
# GitHub helpers
# -----------------------------
def fetch_github_repos(username: str, github_token: str = "") -> List[dict]:
    headers = {"Accept": "application/vnd.github.v3+json"}
    if github_token:
        headers["Authorization"] = f"token {github_token}"
    repos = []
    page = 1
    per_page = 100
    try:
        while True:
            url = f"https://api.github.com/users/{username}/repos?page={page}&per_page={per_page}"
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 404:
                raise RequestException(f"GitHub user {username} not found")
            r.raise_for_status()
            data = r.json()
            if not data:
                break
            for repo in data:
                repos.append({
                    "name": repo.get("name"),
                    "full_name": repo.get("full_name"),
                    "description": repo.get("description") or "",
                    "default_branch": repo.get("default_branch") or "main",
                })
            if len(data) < per_page:
                break
            page += 1
        return repos
    except Exception as e:
        st.error(f"Failed to fetch GitHub repos: {e}")
        return []

def fetch_repo_readme_raw(full_name: str, default_branch: str = "main", github_token: str = "") -> str:
    headers = {}
    if github_token:
        headers["Authorization"] = f"token {github_token}"
    api_url = f"https://api.github.com/repos/{full_name}/readme"
    try:
        r = requests.get(api_url, headers={**headers, "Accept": "application/vnd.github.v3.raw"}, timeout=15)
        if r.status_code == 200:
            return r.text
    except Exception:
        pass
    # fallback to raw.githubusercontent
    try:
        owner, repo = full_name.split("/")
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{default_branch}/README.md"
        r2 = requests.get(raw_url, timeout=15)
        if r2.status_code == 200:
            return r2.text
    except Exception:
        pass
    return ""

# -----------------------------
# LeetCode helpers (best-effort)
# -----------------------------
# Add these imports at the top of your file if not already present:
# from bs4 import BeautifulSoup
# import re

def deep_search(obj, key_name):
    """Recursively search nested dict/list for first occurrence of key_name and return its value."""
    if isinstance(obj, dict):
        if key_name in obj:
            return obj[key_name]
        for v in obj.values():
            found = deep_search(v, key_name)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = deep_search(item, key_name)
            if found is not None:
                return found
    return None

def fetch_leetcode_profile(username: str) -> dict:
    """
    Fetch LeetCode public profile by scraping the user's profile page and extracting the __NEXT_DATA__ JSON.
    Best-effort: returns a dict with keys like 'recentSubmissionList' and 'problemsSolved' when available.
    """
    from bs4 import BeautifulSoup
    import requests
    import json

    profile_url = f"https://leetcode.com/{username}/"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; LeetCodeProfileFetcher/1.0; +https://example.com)"
    }
    try:
        r = requests.get(profile_url, headers=headers, timeout=15)
        r.raise_for_status()
        html = r.text
        soup = BeautifulSoup(html, "html.parser")
        script = soup.find("script", id="__NEXT_DATA__")
        if not script or not script.string:
            # If __NEXT_DATA__ not found, return empty
            return {}

        data = json.loads(script.string)

        # Try common paths for profile data
        # LeetCode uses different structures; deep_search helps find keys like 'matchedUser' or 'recentSubmissionList'
        matched = deep_search(data, "matchedUser")
        if matched:
            return matched

        # Try other plausible keys
        profile_user = deep_search(data, "profileUser")
        if profile_user:
            return profile_user

        # Sometimes the structure nests recent submission list directly
        recent = deep_search(data, "recentSubmissionList")
        problems_solved = deep_search(data, "problemsSolved")
        profile = {}
        if recent:
            profile["recentSubmissionList"] = recent
        if problems_solved is not None:
            profile["problemsSolved"] = problems_solved
        # If we found anything, return it
        if profile:
            return profile

        # Fallback: try to extract some summary info like solved counts from different locations
        summary = {}
        ac_counts = deep_search(data, "acSubmissionNum")
        if ac_counts:
            summary["submitStats"] = {"acSubmissionNum": ac_counts}
        user_slug = deep_search(data, "userSlug")
        if user_slug:
            summary["profile"] = {"userSlug": user_slug}
        if summary:
            return summary

        # Nothing found
        return {}
    except Exception as e:
        # keep it quiet in logs, show friendly message in UI
        st.warning(f"LeetCode scraping failed (profile may be private or page layout changed): {e}")
        return {}


# -----------------------------
# Build docs from users
# -----------------------------
def build_docs_from_user(github_username: str, leetcode_username: str, github_token: str = "") -> List[dict]:
    docs = []
    # GitHub: fetch and read README
    if github_username:
        repos = fetch_github_repos(github_username, github_token)
        st.info(f"Fetched {len(repos)} public repos for GitHub user {github_username}")
        for r in repos:
            readme = fetch_repo_readme_raw(r["full_name"], default_branch=r.get("default_branch", "main"), github_token=github_token)
            text = (r.get("description") or "") + "\n\n" + (readme or "")
            docs.append({
                "source": "github",
                "id": r["full_name"],
                "title": r["full_name"],
                "text": text,
                "meta": {"type": "repo", "description": r.get("description", "")}
            })
    # LeetCode: profile & recent submissions
    if leetcode_username:
        profile = fetch_leetcode_profile(leetcode_username)
        if profile:
            recent = profile.get("recentSubmissionList") or []
            if recent:
                for s in recent:
                    title = s.get("title") or s.get("titleSlug") or "unknown"
                    text = f"LeetCode problem: {title}. Status: {s.get('statusDisplay')} Language: {s.get('lang')}"
                    docs.append({
                        "source": "leetcode",
                        "id": f"lc-{s.get('titleSlug')}-{s.get('id')}",
                        "title": title,
                        "text": text,
                        "meta": {"status": s.get("statusDisplay")}
                    })
            profile_text = f"LeetCode user {leetcode_username}. Problems solved: {profile.get('problemsSolved')}. Reputation: {profile.get('profile', {}).get('reputation')}"
            docs.append({
                "source": "leetcode",
                "id": f"lc-profile-{leetcode_username}",
                "title": f"leetcode-{leetcode_username}",
                "text": profile_text,
                "meta": {}
            })
        else:
            st.info("No LeetCode public data available or username invalid.")
    return docs

# -----------------------------
# Streamlit UI
# -----------------------------
def main():
    st.set_page_config(page_title="LeetCode + GitHub RAG (GROQ)", layout="wide")
    st.title("LeetCode + GitHub RAG prototype — Streamlit + GROQ")

    # Sidebar: keys & inputs
    st.sidebar.header("Setup")
    groq_key_input = st.sidebar.text_input("GROQ API Key (or set GROQ_API_KEY env)", type="password")
    github_token_input = st.sidebar.text_input("GitHub token (optional; increases rate limits)", type="password")

    st.sidebar.markdown("---")
    st.sidebar.header("User inputs (public usernames)")
    gh_user = st.sidebar.text_input("GitHub username (public)")
    lc_user = st.sidebar.text_input("LeetCode username (public)")
    build_index = st.sidebar.button("Fetch users & Build index")
    clear_index = st.sidebar.button("Clear in-memory index")
    st.sidebar.markdown("---")

    # Index overview placeholder
    if "embedder" not in st.session_state:
        st.session_state.embedder = load_embedder()
    if "vindex" not in st.session_state:
        st.session_state.vindex = VectorIndex(EMBED_DIM)
    if "raw_docs" not in st.session_state:
        st.session_state.raw_docs = []

    # Use the UI-provided keys for this session if given
    api_key_for_call = groq_key_input or GROQ_API_KEY_ENV
    github_token_for_call = github_token_input or GITHUB_TOKEN_ENV

    # Build index
    if build_index:
        if not (gh_user or lc_user):
            st.warning("Enter at least one username (GitHub or LeetCode) to fetch and index data.")
        else:
            st.info("Fetching user data (may take a few seconds per repo, rate-limited)...")
            new_docs = build_docs_from_user(gh_user, lc_user, github_token=github_token_for_call)

            texts = []
            metadatas = []
            for d in new_docs:
                chunks = chunk_text(d.get("text", d.get("title", "")), chunk_size=200, overlap=40)
                for i, c in enumerate(chunks):
                    texts.append(c)
                    metadatas.append({
                        "source": d.get("source"),
                        "id": d.get("id"),
                        "title": d.get("title"),
                        "chunk_index": i,
                        "meta": d.get("meta", {})
                    })

            if texts:
                embeddings = embed_texts(st.session_state.embedder, texts)
                st.session_state.vindex.add(embeddings, metadatas)
                st.session_state.raw_docs.extend(new_docs)
                st.success(f"Indexed {len(texts)} chunks from {len(new_docs)} documents")
            else:
                st.warning("No textual content was indexed. The users may have no public content or fetching failed.")

    # Clear index
    if clear_index:
        st.session_state.vindex = VectorIndex(EMBED_DIM)
        st.session_state.raw_docs = []
        st.success("Cleared in-memory index.")

    # Main: query & run RAG
    st.header("Ask the agent / Get recommendations")
    query = st.text_input("Enter a question (e.g. 'Suggest 5 LeetCode problems to practice dynamic programming based on my recent activity')")
    k = st.slider("Retrieve top K chunks", 1, 10, 4)
    temp = st.slider("LLM Temperature", 0.0, 1.0, 0.2)

    if st.button("Run RAG"):
        if not query:
            st.warning("Enter a query first.")
        else:
            # embed query
            qvec = embed_texts(st.session_state.embedder, [query])[0]
            results = st.session_state.vindex.search(qvec, k=k)
            st.subheader("Retrieved chunks")
            retrieved_texts = []
            if not results:
                st.info("No chunks found in index. Build an index first by providing usernames and clicking 'Fetch users & Build index'.")
            for i, (meta, dist) in enumerate(results):
                st.markdown(f"**{i+1}. {meta.get('title')}** — source: {meta.get('source')}, dist: {dist:.4f}")
                # show small snippet if available
                snippet = meta.get("meta", {}).get("description") or ""
                if snippet:
                    st.write(snippet.split("\n")[:3])
                retrieved_texts.append(f"TITLE: {meta.get('title')}\nSOURCE: {meta.get('source')}\nTEXT_SNIPPET: {snippet}\n")

            # build prompt
            context_block = "\n\n---\n\n".join(retrieved_texts) or "(no context indexed)"
            prompt = (
                "You are an expert coding tutor and recommender for practicing algorithms and open-source contributions. "
                "Use the CONTEXT below (GitHub repo READMEs and LeetCode recent problems) to answer the USER QUERY. "
                "Produce a concise, actionable recommendation list (ranked), with a 1-2 sentence reason for each item.\n\n"
                "CONTEXT:\n"
                + context_block
                + "\n\nUSER QUERY:\n"
                + query
                + "\n\nAnswer:\n"
            )

            with st.spinner("Calling GROQ LLM..."):
                answer = call_groq_llm(prompt, max_tokens=512, temperature=temp, api_key_override=api_key_for_call)
            st.subheader("LLM Answer")
            st.write(answer)

    # Sidebar index stats
    st.sidebar.write(f"Documents indexed: {len(st.session_state.raw_docs)}")
    try:
        total_vectors = st.session_state.vindex.index.ntotal
    except Exception:
        total_vectors = 0
    st.sidebar.write(f"Chunks indexed (vectors): {total_vectors}")

    st.markdown("---")
    st.caption("Prototype: adapt ingestion for more complete LeetCode scraping or GitHub OAuth as needed. This is meant as a development prototype.")

if __name__ == "__main__":
    main()
