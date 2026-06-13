from vector_store import find_best_jd
from openai import OpenAI
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
import os
from model import ResumeAnalysis
from langgraph.checkpoint.memory import MemorySaver


from langgraph.graph import StateGraph, START, END
from agent import ResumeState

load_dotenv()

memory = MemorySaver()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

parser = PydanticOutputParser(pydantic_object=ResumeAnalysis)
format_instructions = parser.get_format_instructions()

# Node 1 - Retrieve best JD
def retrieve_jd(state: ResumeState) -> ResumeState:
    print("\n[Node 1] Retrieving best matching JD...")
    best_jd = find_best_jd(state["resume_text"])
    return {"best_jd": best_jd}

# Node 2 - Analyze resume against JD
def analyze_resume(state: ResumeState) -> ResumeState:
    print("\n[Node 2] Analyzing resume...")
    
    system_prompt = """
    You are an experienced HR professional.
    Extract resume information and evaluate against the job description.
    Rules:
    * Extract only explicitly stated information
    * confidence: "high" if verbatim in resume, "inferred" if assumed
    * match_score: 0-100 based on JD fit
    * missing_skills: skills in JD not found in resume, return [] if none
    * Never return "not found" for missing_skills, always return a list
    * missing_skills must only contain technical skills like tools, languages, frameworks
    * Never include job titles, roles, or seniority levels in missing_skills
    * missing_skills must only be specific tools, languages or frameworks
    * Never include generic words, phrases, job titles or soft skills in missing_skills
    * missing_skills maximum 10 items
    
    {format_instructions}
    """.format(format_instructions=format_instructions)

    response = client.chat.completions.create(
        model="meta/llama-3.1-8b-instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Resume:\n{state['resume_text']}\n\nJob Description:\n{state['best_jd']}"}
        ],
        temperature=0.1
    )
    
    analysis = parser.parse(response.choices[0].message.content)
    return {"analysis": analysis}

# Node 3 - Generate human readable feedback
def generate_feedback(state: ResumeState) -> ResumeState:
    print("\n[Node 3] Generating feedback...")
    
    analysis = state["analysis"]
    
    prompt = f"""
    Based on this resume analysis, write a short 3-4 line professional feedback 
    for the candidate. Be constructive and specific.
    
    Match Score: {analysis.match_score}/100
    Missing Skills: {analysis.missing_skills}
    Experience: {analysis.years_of_experience}
    """
    
    response = client.chat.completions.create(
        model="meta/llama-3.1-8b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    
    feedback = response.choices[0].message.content
    return {"feedback": feedback}

# Node 4 - Check for hallucinations
def check_hallucination(state: ResumeState) -> ResumeState:
    print("\n[Node 4] Checking for hallucinations...")
    
    analysis = state["analysis"]

    # from model import Skill
    # fake_skill = Skill(skill="Kubernetes", confidence="high")
    # analysis.technical_skills.append(fake_skill)
    # print(f"  [TEST] Injected fake skill: Kubernetes")

    resume_text = state["resume_text"].lower()
    
    verified_skills = []
    hallucinated_skills = []
    
    for skill in analysis.technical_skills:
        if skill.skill.lower() in resume_text:
            verified_skills.append(skill)
        else:
            hallucinated_skills.append(skill.skill)
    
    if hallucinated_skills:
        print(f"  ⚠️  Hallucinated skills removed: {hallucinated_skills}")
    else:
        print(f"  ✅ All skills verified against resume")
    
    # Update analysis with only verified skills
    analysis.technical_skills = verified_skills
    return {"analysis": analysis}

# Node 5 - asks human for approval
def human_approval(state: ResumeState) -> ResumeState:
    # Auto approve in UI mode
    return {"approved": True}

# def human_approval(state: ResumeState) -> ResumeState:
#     print("\n[HITL] Resume analysis complete.")
#     print(f"Match Score: {state['analysis'].match_score}/100")
#     print(f"Missing Skills: {state['analysis'].missing_skills}")
    
#     approval = input("\nShall I generate detailed feedback? (yes/no): ")
    
#     return {"approved": approval.lower() == "yes"}

# Comditoonal Edge 
def should_generate_feedback(state: ResumeState) -> str:
    if state.get("approved"):
        return "generate_feedback"
    else:
        return "end_without_feedback"

def end_without_feedback(state: ResumeState) -> ResumeState:
    print("\nFeedback generation skipped by user.")
    return {"feedback": "skipped"}

# Build graph
graph_builder = StateGraph(ResumeState)

# Add all nodes
graph_builder.add_node("retrieve_jd", retrieve_jd)
graph_builder.add_node("analyze_resume", analyze_resume)
graph_builder.add_node("check_hallucination", check_hallucination)
graph_builder.add_node("human_approval", human_approval)
graph_builder.add_node("generate_feedback", generate_feedback)
graph_builder.add_node("end_without_feedback", end_without_feedback)

# Wire edges
graph_builder.add_edge(START, "retrieve_jd")
graph_builder.add_edge("retrieve_jd", "analyze_resume")
graph_builder.add_edge("analyze_resume", "check_hallucination")
graph_builder.add_edge("check_hallucination", "human_approval")

# Conditional edge after human approval
graph_builder.add_conditional_edges(
    "human_approval",
    should_generate_feedback,
    {
        "generate_feedback": "generate_feedback",
        "end_without_feedback": "end_without_feedback"
    }
)

graph_builder.add_edge("generate_feedback", END)
graph_builder.add_edge("end_without_feedback", END)

graph = graph_builder.compile(checkpointer=memory)

if __name__ == "__main__":
    sample_resume = """
    John Doe
    Software Engineer with 4 years of experience.
    Skills: Python, FastAPI, PostgreSQL, Docker
    Education: B.Tech Computer Science, 2019
    """

    initial_state = {"resume_text": sample_resume}
    config = {"configurable": {"thread_id": "resume_001"}}
    final_state = graph.invoke(initial_state, config=config)

    print("\n--- FINAL REPORT ---")
    print(f"Match Score: {final_state['analysis'].match_score}/100")
    print(f"Missing Skills: {final_state['analysis'].missing_skills}")
    print(f"\nFeedback:\n{final_state['feedback']}")