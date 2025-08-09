from flask import Flask, request, jsonify
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

os.environ["OPENAI_API_KEY"] = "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"


# ... app = Flask(__name__) 및 DB 설정 ...
app = Flask(__name__)

# --- RAG 셋업: 서버 시작 시 벡터 저장소를 로드 ---
try:
    print("AI 모델 및 벡터 저장소를 로딩합니다...")
    embeddings = OpenAIEmbeddings()
    # 로컬에 저장된 벡터 저장소를 로드합니다.
    vector_store = FAISS.load_local("faiss_index_rules", embeddings, allow_dangerous_deserialization=True)
    # 검색기(retriever)를 생성합니다.
    retriever = vector_store.as_retriever()
    print("로딩이 완료되었습니다.")
except Exception as e:
    print(f"로딩 중 에러 발생: {e}")
    retriever = None
# app.py 에 이어서 작성

# 프롬프트 템플릿 정의
template = """당신은 회사 규정을 정확하게 알려주는 AI 비서입니다. 
반드시 아래 [참고 자료]에 있는 내용만을 바탕으로 질문에 답변해주세요.
자료에 없는 내용은 '해당 정보를 찾을 수 없습니다'라고 답변하세요.

[참고 자료]
{context}

[질문]
{question}
"""
prompt = ChatPromptTemplate.from_template(template)
model = ChatOpenAI()

# RAG 체인(Chain) 정의
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)


@app.route('/rag', methods=['POST'])
def rag():
    question = request.json.get("question")
    answer = rag_chain.invoke(question)
    return jsonify({"answer": answer})