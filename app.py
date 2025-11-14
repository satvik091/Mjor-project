import streamlit as st
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import json
from typing import List, Dict, Tuple
import time
from datetime import datetime

# Page config
st.set_page_config(page_title="GitHub RAG", page_icon="🔍", layout="wide")

# Initialize session state
if 'index' not in st.session_state:
    st.session_state.index = None
if 'chunks' not in st.session_state:
    st.session_state.chunks = []
if 'embeddings_model' not in st.session_state:
    st.session_state.embeddings_model = None
if 'github_data' not in st.session_state:
    st.session_state.github_data = {}

# Constants
DEFAULT_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def fetch_github_repos(username: str) -> List[Dict]:
    """Fetch all public repositories for a GitHub user"""
    try:
        url = f"https://api.github.com/users/{username}/repos"
        params = {"per_page": 100, "type": "public"}
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error fetching repos: {str(e)}")
        return []

def fetch_repo_contents(username: str, repo_name: str, path: str = "") -> List[Dict]:
    """Recursively fetch repository contents"""
    try:
        url = f"https://api.github.com/repos/{username}/{repo_name}/contents/{path}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return response.json()
    except:
        return []

def fetch_file_content(username: str, repo_name: str, file_path: str) -> str:
    """Fetch content of a specific file"""
    try:
        url = f"https://api.github.com/repos/{username}/{repo_name}/contents/{file_path}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if data.get('encoding') == 'base64':
            import base64
            content = base64.b64decode(data['content']).decode('utf-8', errors='ignore')
            return content
        return ""
    except:
        return ""

def fetch_commits(username: str, repo_name: str) -> List[Dict]:
    """Fetch commit history for a repository"""
    try:
        url = f"https://api.github.com/repos/{username}/{repo_name}/commits"
        params = {"per_page": 100}
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except:
        return []

def process_github_data(username: str) -> List[str]:
    """Process all GitHub data into text chunks"""
    chunks = []
    
    with st.spinner("Fetching repositories..."):
        repos = fetch_github_repos(username)
        st.info(f"Found {len(repos)} repositories")
    
    progress_bar = st.progress(0)
    
    for idx, repo in enumerate(repos):
        repo_name = repo['name']
        repo_desc = repo.get('description', 'No description')
        
        # Add repo metadata
        repo_chunk = f"""Repository: {repo_name}
Description: {repo_desc}
Language: {repo.get('language', 'Unknown')}
Stars: {repo.get('stargazers_count', 0)}
Forks: {repo.get('forks_count', 0)}
Created: {repo.get('created_at', 'Unknown')}
Updated: {repo.get('updated_at', 'Unknown')}
URL: {repo.get('html_url', '')}
"""
        chunks.append(repo_chunk)
        
        # Fetch README
        readme_content = fetch_file_content(username, repo_name, "README.md")
        if readme_content:
            chunks.append(f"Repository: {repo_name}\nREADME:\n{readme_content[:2000]}")
        
        # Fetch code files (limited to avoid rate limits)
        contents = fetch_repo_contents(username, repo_name)
        code_files = [f for f in contents if isinstance(f, dict) and f.get('type') == 'file' 
                      and any(f['name'].endswith(ext) for ext in ['.py', '.js', '.java', '.cpp', '.go', '.rs', '.md'])]
        
        for file in code_files[:10]:  # Limit files per repo
            file_content = fetch_file_content(username, repo_name, file['path'])
            if file_content:
                chunks.append(f"Repository: {repo_name}\nFile: {file['path']}\n{file_content[:1500]}")
        
        # Fetch commits
        commits = fetch_commits(username, repo_name)
        for commit in commits[:20]:  # Limit commits
            commit_info = commit.get('commit', {})
            commit_chunk = f"""Repository: {repo_name}
Commit: {commit.get('sha', '')[:8]}
Author: {commit_info.get('author', {}).get('name', 'Unknown')}
Date: {commit_info.get('author', {}).get('date', 'Unknown')}
Message: {commit_info.get('message', '')}
"""
            chunks.append(commit_chunk)
        
        progress_bar.progress((idx + 1) / len(repos))
        time.sleep(0.1)  # Rate limiting
    
    return chunks

def create_embeddings_and_index(chunks: List[str]) -> Tuple[faiss.IndexFlatL2, SentenceTransformer]:
    """Create FAISS index from text chunks"""
    with st.spinner("Loading embedding model..."):
        model = SentenceTransformer(EMBEDDING_MODEL)
    
    with st.spinner("Creating embeddings..."):
        embeddings = model.encode(chunks, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
    
    with st.spinner("Building FAISS index..."):
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
    
    return index, model

def retrieve_top_k(query: str, k: int = 5) -> List[str]:
    """Retrieve top-K relevant chunks"""
    if st.session_state.index is None or st.session_state.embeddings_model is None:
        return []
    
    query_embedding = st.session_state.embeddings_model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    
    distances, indices = st.session_state.index.search(query_embedding, k)
    
    results = []
    for idx in indices[0]:
        if idx < len(st.session_state.chunks):
            results.append(st.session_state.chunks[idx])
    
    return results

def call_llm(prompt: str, api_endpoint: str, api_key: str, model: str, max_retries: int = 3) -> str:
    """Call LLM with robust error handling and fallback"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 2000
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                api_endpoint,
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            data = response.json()
            
            # Handle different API response formats
            if 'choices' in data:
                return data['choices'][0]['message']['content']
            elif 'message' in data:
                return data['message']['content']
            elif 'content' in data:
                return data['content']
            else:
                return str(data)
                
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                st.warning(f"Request timeout, retrying... (Attempt {attempt + 2}/{max_retries})")
                time.sleep(2 ** attempt)
            else:
                return "❌ Error: Request timed out after multiple attempts. Please try again later."
                
        except requests.exceptions.ConnectionError:
            if attempt < max_retries - 1:
                st.warning(f"Connection error, retrying... (Attempt {attempt + 2}/{max_retries})")
                time.sleep(2 ** attempt)
            else:
                return "❌ Error: Cannot reach the API endpoint. Please check your endpoint URL and network connection."
                
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                return "❌ Error: Invalid API key. Please check your credentials."
            elif e.response.status_code == 429:
                if attempt < max_retries - 1:
                    st.warning(f"Rate limit hit, retrying... (Attempt {attempt + 2}/{max_retries})")
                    time.sleep(5 ** attempt)
                else:
                    return "❌ Error: Rate limit exceeded. Please try again later."
            else:
                return f"❌ Error: HTTP {e.response.status_code} - {e.response.text}"
                
        except Exception as e:
            return f"❌ Error: {str(e)}"
    
    return "❌ Error: Max retries exceeded."

# UI
st.title("🔍 GitHub RAG with Llama-3.3-70b")
st.markdown("Query GitHub repositories using AI-powered retrieval")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    github_username = st.text_input("GitHub Username", placeholder="octocat")
    
    st.divider()
    
    st.subheader("LLM Settings")
    api_endpoint = st.text_input(
        "API Endpoint",
        value="https://api.groq.com/openai/v1/chat/completions",
        help="OpenAI-compatible API endpoint"
    )
    
    api_key = st.text_input("API Key", type="password", help="Your API key for the LLM provider")
    
    model_name = st.text_input("Model", value=DEFAULT_MODEL)
    
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=20, value=5)
    
    st.divider()
    
    if st.button("🔄 Fetch & Index GitHub Data", type="primary", use_container_width=True):
        if not github_username:
            st.error("Please enter a GitHub username")
        else:
            try:
                chunks = process_github_data(github_username)
                
                if chunks:
                    st.success(f"✅ Collected {len(chunks)} chunks")
                    
                    index, model = create_embeddings_and_index(chunks)
                    
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.embeddings_model = model
                    st.session_state.github_data['username'] = github_username
                    st.session_state.github_data['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    
                    st.success("✅ Index created successfully!")
                else:
                    st.error("No data collected")
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    if st.session_state.index is not None:
        st.success(f"✅ Index ready ({len(st.session_state.chunks)} chunks)")
        st.info(f"User: {st.session_state.github_data.get('username', 'N/A')}")

# Main interface
if st.session_state.index is None:
    st.info("👈 Enter a GitHub username and click 'Fetch & Index GitHub Data' to begin")
else:
    st.success(f"Index loaded with {len(st.session_state.chunks)} chunks")
    
    query = st.text_area("Enter your query:", placeholder="What are the main projects? What languages are used?", height=100)
    
    col1, col2 = st.columns([1, 5])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    
    if search_button and query:
        if not api_key:
            st.error("Please provide an API key in the sidebar")
        else:
            with st.spinner("Retrieving relevant context..."):
                relevant_chunks = retrieve_top_k(query, k=top_k)
            
            if relevant_chunks:
                with st.expander("📄 Retrieved Context", expanded=False):
                    for i, chunk in enumerate(relevant_chunks, 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.code(chunk[:500] + "..." if len(chunk) > 500 else chunk)
                        st.divider()
                
                context = "\n\n".join(relevant_chunks)
                
                prompt = f"""Based on the following GitHub data, answer the user's question.

Context:
{context}

Question: {query}

Provide a detailed and accurate answer based only on the provided context."""

                with st.spinner("Generating response..."):
                    response = call_llm(prompt, api_endpoint, api_key, model_name)
                
                st.markdown("### 💬 Response")
                st.markdown(response)
            else:
                st.warning("No relevant chunks found")

# Footer
st.divider()
st.caption("Built with Streamlit • Sentence Transformers • FAISS • Llama-3.3-70b")