from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
import requests
import os

load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    max_tokens=4096
)

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def fetch_repo_content(owner, repo_name, path=""):
    url = f"https://api.github.com/repos/{owner}/{repo_name}/contents/{path}"
    headers = {"Authorization": f"Bearer {GITHUB_TOKEN}"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    return response.json()

def download_url(file_info):
    if file_info["type"] == 'file':
        url = file_info["download_url"]
        response = requests.get(url)
        response.raise_for_status()
        return response.text
    return None

def code_splitter(code, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n"]
    )
    doc = Document(page_content=code)
    return splitter.split_text(doc.page_content)

code_review_prompt = PromptTemplate(
    template="""
You are an expert software engineer and code reviewer.

Please review the following code {code} from the file: {filename}.

Your review should include:

1. **Bugs / logical errors**
2. **Performance issues**
3. **Code style & best practices**
4. **Suggested fixes / improvements**

If the code is already clean, encourage the author for writing such good code.
""",
    input_variables=["filename", "code"]
)

def review_repo(owner, repo_name):

    files = fetch_repo_content(owner, repo_name)
    print(f"Fetched {len(files)} files from {owner}/{repo_name}")
    all_reviews = []

    for file in files:
        if file["type"] != "file":
            continue

        print(f"Reviewing file: {file['name']}")
        content = download_url(file)
        if not content:
            continue

        chunks = [c for c in code_splitter(content) if c.strip()]
        for chunk in chunks:
            prompt = code_review_prompt.invoke({"filename": file["name"], "code": chunk})
            review = model.invoke(prompt)
            all_reviews.append({
                "file": file["name"],
                "review": review.content
            })
            print(review.content)
    return all_reviews

def review_repository(repo_url):
    try:
        parts = repo_url.rstrip("/").split("/")
        owner, repo = parts[-2], parts[-1]

        print(f"Reviewing repository: {owner}/{repo}...")
        result = review_repo(owner, repo)
        return result
    except Exception as e:
        return {"error": str(e)}
