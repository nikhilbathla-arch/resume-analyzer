from typing import TypedDict, List
from model import ResumeAnalysis

class ResumeState(TypedDict):
    resume_text: str
    best_jd: str
    analysis: ResumeAnalysis
    feedback: str
    approved: bool