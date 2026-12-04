"""Part E4: the care console. Offline only: no key, no network, no public address.

Run locally:  streamlit run app.py
"""
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Store, answer, load_choice


@st.cache_resource
def get_store():
    """Build the chunk store once, with the configuration selected in Part E2 (outputs/rag_choice.json)."""
    choice = load_choice()
    return Store(choice["strategy"]), choice


st.title("Care desk assistant (offline demo)")
st.caption("Answers only from the fictional help-centre articles. Synthetic data; stand-in language model.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: %s" % decision)
        outcome = "blocked: %s" % decision
    else:
        store, choice = get_store()
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "refused: %s" % reply
        else:
            st.success(reply)
            outcome = "answered: %s" % reply
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s  \n%s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
