import streamlit as st
from pdf_parser import extract_text_from_pdf
from main import graph, memory
from langgraph.checkpoint.memory import MemorySaver
import tempfile
import os
os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

st.set_page_config(page_title="Resume Analyzer", layout="centered")

st.title("🎯 Resume Analyzer")
st.caption("Powered by NVIDIA NIM + LangGraph + RAG")

# File upload
uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
resume_text_input = st.text_area("Or paste your resume text here", height=200)

analyze_button = st.button("Analyze Resume")

if analyze_button:
    # Get resume text
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        resume_text = extract_text_from_pdf(tmp_path)
        os.unlink(tmp_path)
    elif resume_text_input:
        resume_text = resume_text_input
    else:
        st.warning("Please upload a PDF or paste resume text.")
        st.stop()

    with st.spinner("Analyzing your resume..."):
        import uuid
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        initial_state = {"resume_text": resume_text}
        final_state = graph.invoke(initial_state, config=config)

    # Display results
    analysis = final_state["analysis"]

    st.success("Analysis Complete!")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Match Score", f"{analysis.match_score}/100")
    with col2:
        st.metric("Skills Found", len(analysis.technical_skills))

    st.subheader("Technical Skills")
    for skill in analysis.technical_skills:
        color = "🟢" if skill.confidence == "high" else "🟡"
        st.write(f"{color} {skill.skill} — {skill.confidence}")

    st.subheader("Missing Skills")
    if analysis.missing_skills:
        for skill in analysis.missing_skills:
            st.write(f"🔴 {skill}")
    else:
        st.write("✅ No missing skills!")

    st.subheader("Experience")
    st.write(analysis.years_of_experience)

    st.subheader("Education")
    st.write(analysis.education)

    st.subheader("Feedback")
    st.info(final_state.get("feedback", "No feedback generated."))