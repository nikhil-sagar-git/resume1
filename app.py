from flask import Flask, render_template, request, jsonify
import pdfplumber
from flask_cors import CORS
import spacy
import re
import os

from spacy.matcher import PhraseMatcher
from role_skills import ROLE_SKILLS

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

nlp = spacy.load("en_core_web_sm")

# ----------------------------------
# Skill Aliases
# ----------------------------------

SKILL_ALIASES = {
    "ml": "machine learning",
    "dl": "deep learning",
    "llms": "llm",
    "large language models": "llm",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "js": "javascript",
    "node": "nodejs",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "ci cd": "ci/cd"
}

# ----------------------------------
# Collect all skills
# ----------------------------------

ALL_SKILLS = set()

for role in ROLE_SKILLS.values():
    ALL_SKILLS.update(role)

ALL_SKILLS = list(ALL_SKILLS)

# ----------------------------------
# Phrase Matcher
# ----------------------------------

matcher = PhraseMatcher(
    nlp.vocab,
    attr="LOWER"
)

patterns = [
    nlp.make_doc(skill)
    for skill in ALL_SKILLS
]

matcher.add(
    "SKILLS",
    patterns
)

# ----------------------------------
# PDF Extraction
# ----------------------------------

def extract_pdf_text(pdf_path):

    text = ""

    try:

        with pdfplumber.open(pdf_path) as pdf:

            for page in pdf.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

    except Exception as e:

        print("PDF Error:", e)

    return text


# ----------------------------------
# Name Extraction
# ----------------------------------

def extract_name(text):

    lines = text.split("\n")

    for line in lines[:10]:

        line = line.strip()

        if (
            len(line.split()) <= 4
            and line.replace(" ", "").isalpha()
        ):
            return line.title()

    doc = nlp(text[:1000])

    for ent in doc.ents:

        if ent.label_ == "PERSON":

            if len(ent.text.split()) <= 4:
                return ent.text

    return "Not Found"


# ----------------------------------
# Email
# ----------------------------------

def extract_email(text):

    pattern = r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'

    match = re.search(pattern, text)

    return match.group() if match else "Not Found"


# ----------------------------------
# Phone
# ----------------------------------

def extract_phone(text):

    pattern = r'(\+91[\-\s]?)?[6-9]\d{9}'

    match = re.search(pattern, text)

    return match.group() if match else "Not Found"


# ----------------------------------
# Experience
# ----------------------------------

def extract_experience(text):

    patterns = [

        r'(\d+)\+?\s+years?\s+of\s+experience',

        r'(\d+)\+?\s+years?\s+experience',

        r'experience\s*:\s*(\d+)'
    ]

    years = []

    text = text.lower()

    for pattern in patterns:

        matches = re.findall(pattern, text)

        for match in matches:
            years.append(int(match))

    if years:
        return max(years)

    return 0


# ----------------------------------
# Skills Extraction
# ----------------------------------

def extract_skills(text):

    text = text.lower()

    for alias, original in SKILL_ALIASES.items():
        text = text.replace(alias, original)

    doc = nlp(text)

    matches = matcher(doc)

    skills = set()

    for match_id, start, end in matches:

        skill = doc[start:end].text.lower()

        skills.add(skill)

    return sorted(list(skills))


# ----------------------------------
# Resume Completeness
# ----------------------------------

def resume_completeness(text):

    text = text.lower()

    score = 0

    checks = {

        "email":
            extract_email(text) != "Not Found",

        "phone":
            extract_phone(text) != "Not Found",

        "education":
            any(
                x in text
                for x in [
                    "education",
                    "b.tech",
                    "btech",
                    "m.tech",
                    "degree"
                ]
            ),

        "projects":
            "project" in text,

        "skills":
            "skill" in text,

        "experience":
            "experience" in text,

        "github":
            "github" in text,

        "linkedin":
            "linkedin" in text,

        "certification":
            (
                "certification" in text
                or
                "certificate" in text
            ),

        "achievements":
            (
                "achievement" in text
                or
                "award" in text
            )
    }

    total_checks = len(checks)

    completed = sum(
        checks.values()
    )

    score = int(
        (completed / total_checks)
        * 100
    )

    return score


# ----------------------------------
# Experience Score
# ----------------------------------

def experience_score(exp):

    if exp >= 5:
        return 100

    if exp >= 3:
        return 85

    if exp >= 2:
        return 70

    if exp >= 1:
        return 50

    return 20


# ----------------------------------
# ATS Score
# ----------------------------------

def calculate_ats_score(
        resume_skills,
        required_skills,
        exp,
        completeness):

    matched = list(
        set(resume_skills)
        &
        set(required_skills)
    )

    missing = list(
        set(required_skills)
        -
        set(resume_skills)
    )

    skill_score = 0

    if len(required_skills):

        skill_score = (
            len(matched)
            /
            len(required_skills)
        ) * 100

    exp_score = experience_score(exp)

    final_score = int(

        (skill_score * 0.6)

        +

        (exp_score * 0.2)

        +

        (completeness * 0.2)
    )

    return (
        final_score,
        matched,
        missing
    )


# ----------------------------------
# Recommendations
# ----------------------------------

def recommendations(missing):

    recs = []

    for skill in missing:

        recs.append(
            f"Learn {skill}"
        )

        recs.append(
            f"Build a project using {skill}"
        )

    return recs[:8]


# ----------------------------------
# Hiring Probability
# ----------------------------------

def hiring_probability(score):

    if score >= 85:
        return "High"

    if score >= 65:
        return "Medium"

    return "Low"


# ----------------------------------
# Home
# ----------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ----------------------------------
# Analyze
# ----------------------------------

@app.route(
    "/analyze",
    methods=["POST"]
)
def analyze():

    role = request.form.get(
        "role"
    ).lower()

    if role not in ROLE_SKILLS:

        return jsonify({

            "error":
            "Role not supported"
        })

    file = request.files["resume"]

    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(file_path)

    resume_text = extract_pdf_text(
        file_path
    )

    resume_skills = extract_skills(
        resume_text
    )

    required_skills = ROLE_SKILLS[
        role
    ]

    exp = extract_experience(
        resume_text
    )

    completeness = (
        resume_completeness(
            resume_text
        )
    )

    score, matched, missing = (
        calculate_ats_score(
            resume_skills,
            required_skills,
            exp,
            completeness
        )
    )

    result = {

        "name":
            extract_name(
                resume_text
            ),

        "email":
            extract_email(
                resume_text
            ),

        "phone":
            extract_phone(
                resume_text
            ),

        "experience":
            exp,

        "ats_score":
            score,

        "resume_skills":
            resume_skills,

        "required_skills":
            required_skills,

        "matched_skills":
            matched,

        "missing_skills":
            missing,

        "completeness":
            completeness,

        "hiring_probability":
            hiring_probability(
                score
            ),

        "recommendations":
            recommendations(
                missing
            )
    }

    return jsonify(
        result
    )


# ----------------------------------
# Run
# ----------------------------------

# if __name__ == "__main__":

#     app.run(
#         debug=True
#     )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT",5000))
    )