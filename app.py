import streamlit as st
from documents import DOCUMENTS
from rag_bot import filter_dances, create_rag_bot, query_bot

st.set_page_config(page_title="Dance Style Recommender Bot", page_icon="💃", layout="centered")
st.title("💃 Dance Style Recommender Bot")
st.write("Get dance style suggestions based on your preferences.")

energy = st.selectbox("Select Energy Level", options=["", "low", "medium", "high"])
region = st.selectbox("Select Region", options=["", "South India", "North India", "East India", "West India", "Northeast India", "Spain", "Ireland", "Brazil", "Argentina", "China", "Europe", "USA", "Latin America"])
skill = st.selectbox("Select Skill Level", options=["", "beginner", "intermediate", "intermediate to advanced", "advanced", "professional"])

query_input = st.text_input("Ask me about a dance style or type your preferences!")

if st.button("Get Recommendations"):
    prefs = {
        "energy_level": energy if energy else None,
        "region": region if region else None,
        "skill_level": skill if skill else None,
    }
    filtered_docs = filter_dances(prefs, DOCUMENTS)

    if not filtered_docs:
        st.warning("No dances found matching your preferences. Try changing the filters.")
    else:
        qa_chain = create_rag_bot(filtered_docs)
        if query_input.strip() == "":
            # If no specific question, just list the filtered dances briefly
            st.write("### Here are some dances matching your preferences:")
            for doc in filtered_docs:
                st.write(f"**{doc['title']}** — {doc['content'][:200]}...")
                st.write("---")
        else:
            with st.spinner("Searching for the best answer..."):
                result = query_bot(qa_chain, query_input)
            st.subheader("Answer")
            st.write(result["answer"])
            if result["sources"]:
                st.subheader("Sources")
                st.write(", ".join(result["sources"]))
