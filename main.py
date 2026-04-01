from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import shutil
import os


# ベクトルDBが既に存在する場合に削除
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")

LLM_MODEL = "phi4:14b"
EMBED_MODEL = "nomic-embed-text"

llm = OllamaLLM(model=LLM_MODEL)
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

# PDFの読み込み
# 出典: 自転車を安全・安心に利用するために－自転車への交通反則通告制度（青切符）の導入－（自転車ルールブック）（PDF）
# https://www.npa.go.jp/bureau/traffic/bicycle/portal/pdf/guide_traffic-rules.pdf
loader = PyMuPDFLoader("./document.pdf")
documents = loader.load()

questions = [
    "自転車の青切符制度とは何ですか？",
    "何歳以上の人が、青切符の対象になりますか？",
    "骨伝導イヤホンは、罰則の対象になりますか？",
]

# テキストの分割
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)
splits = text_splitter.split_documents(documents)

# ベクトルDBへの格納
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory="./chroma_db",
)

# 質問に対して関連するチャンクをベクトルDBから検索するオブジェクトを作成
# 質問に近いチャンクを上位k件取得
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# プロンプト（RAGあり）
rag_prompt = ChatPromptTemplate.from_template("""
以下のコンテキストを参考に質問に答えてください。
コンテキストに情報がない場合は、その旨を伝えてください。

コンテキスト:
{context}

質問: {question}

回答:
""")

# プロンプト（RAGなし）
plain_prompt = ChatPromptTemplate.from_template("""
質問に答えてください。

質問: {question}

回答:
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# RAGチェーン
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

# RAGなしチェーン
plain_chain = (
    {"question": RunnablePassthrough()}
    | plain_prompt
    | llm
    | StrOutputParser()
)

# 実行
if __name__ == "__main__":
    for question in questions:
        print("=" * 60)
        print(f"質問: {question}")

        docs = retriever.invoke(question)
        print("\n--- 取得したコンテキスト ---")
        for i, doc in enumerate(docs):
            print(f"[{i+1}] {doc.page_content}")

        print("\n--- RAGあり ---")
        for chunk in rag_chain.stream(question):
            print(chunk, end="", flush=True)
        print()

        print("\n--- RAGなし ---")
        for chunk in plain_chain.stream(question):
            print(chunk, end="", flush=True)
        print()
