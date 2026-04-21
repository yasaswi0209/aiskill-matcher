from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import Optional, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fastapi.middleware.cors import CORSMiddleware
import fitz  # PyMuPDF
import os

# create static folder (safe)
os.makedirs("static", exist_ok=True)

app = FastAPI()

# ✅ Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Request model
class MatchRequest(BaseModel):
    resume: Optional[str] = None
    job: Optional[str] = None

# ✅ Skills database
skills_db = [
    "python", "java", "react", "flask", "fastapi",
    "machine learning", "nlp", "sql", "mysql",
    "aws", "docker", "kubernetes", "css", "javascript",
    "html", "pandas", "numpy", "deep learning"
]

# ✅ Sample jobs
job_descriptions = [
    "Python developer with experience in Flask, FastAPI, and APIs",
    "Data scientist with machine learning, NLP, pandas, numpy",
    "Frontend developer with React, JavaScript, HTML, CSS",
    "Backend engineer with Java, Spring Boot, MySQL, AWS"
]

# 🔍 PDF TEXT EXTRACTION (FIXED)
async def extract_text_from_pdf(file: UploadFile):
    try:
        pdf_bytes = await file.read()

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        text = ""
        for page in doc:
            text += page.get_text("text")

        doc.close()

        print("Extracted text length:", len(text))

        return text.strip()

    except Exception as e:
        print("PDF extraction error:", e)
        return ""

# 🔍 Extract skills
def extract_skills(text: str) -> List[str]:
    text = text.lower()
    return list(set([skill for skill in skills_db if skill in text]))

# 🔍 Similarity
def calculate_similarity(text1: str, text2: str) -> float:
    documents = [text1, text2]
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(documents)
    return cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]

# 🏠 Home
@app.get("/")
def home():
    return {"message": "🚀 AI Resume Analyzer API Running"}

# 📄 Extract PDF text (NEW API)
@app.post("/extract_pdf")
async def extract_pdf(file: UploadFile = File(...)):
    text = await extract_text_from_pdf(file)
    return {
        "extracted_text": text
    }

# 🎯 MATCH USING TEXT
@app.post("/match")
def match(data: MatchRequest):
    if not data.resume or not data.job:
        return {"error": "Resume and Job description required"}

    score = calculate_similarity(data.job, data.resume)

    resume_skills = extract_skills(data.resume)
    job_skills = extract_skills(data.job)

    return {
        "match_score": round(score * 100, 2),
        "matched_skills": list(set(resume_skills) & set(job_skills)),
        "missing_skills": list(set(job_skills) - set(resume_skills)),
        "resume_skills": resume_skills,
        "job_skills": job_skills
    }

# 📄 MATCH USING PDF
@app.post("/upload_and_match")
async def upload_and_match(file: UploadFile = File(...), job: str = ""):
    resume_text = await extract_text_from_pdf(file)

    if not resume_text:
        return {"error": "Could not extract text from PDF"}

    score = calculate_similarity(job, resume_text)

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job)

    return {
        "match_score": round(score * 100, 2),
        "matched_skills": list(set(resume_skills) & set(job_skills)),
        "missing_skills": list(set(job_skills) - set(resume_skills)),
        "resume_skills": resume_skills,
        "job_skills": job_skills
    }

# 📊 MATCH ALL (TEXT)
@app.post("/match_all")
def match_all(data: MatchRequest):
    if not data.resume:
        return {"error": "Resume required"}

    results = []

    for job in job_descriptions:
        score = calculate_similarity(job, data.resume)

        resume_skills = extract_skills(data.resume)
        job_skills = extract_skills(job)

        results.append({
            "job": job,
            "score": round(score * 100, 2),
            "matched_skills": list(set(resume_skills) & set(job_skills)),
            "missing_skills": list(set(job_skills) - set(resume_skills))
        })

    return {
        "results": sorted(results, key=lambda x: x["score"], reverse=True)
    }

# 📊 MATCH ALL (PDF)
@app.post("/upload_and_match_all")
async def upload_and_match_all(file: UploadFile = File(...)):
    resume_text = await extract_text_from_pdf(file)

    if not resume_text:
        return {"error": "Could not extract text from PDF"}

    results = []

    for job in job_descriptions:
        score = calculate_similarity(job, resume_text)

        resume_skills = extract_skills(resume_text)
        job_skills = extract_skills(job)

        results.append({
            "job": job,
            "score": round(score * 100, 2),
            "matched_skills": list(set(resume_skills) & set(job_skills)),
            "missing_skills": list(set(job_skills) - set(resume_skills))
        })

    return {
        "results": sorted(results, key=lambda x: x["score"], reverse=True)
    }