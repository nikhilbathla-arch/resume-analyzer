from pydantic import BaseModel
from typing import List, Literal

class Skill(BaseModel):
    skill: str
    confidence: Literal["high", "inferred"]

class ResumeAnalysis(BaseModel):
    technical_skills: List[Skill]
    soft_skills: str
    years_of_experience: str
    education: str
    match_score: int
    missing_skills: List[str] = []  # default empty list