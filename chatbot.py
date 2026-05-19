import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot")

st.title("🤖 AI FAQ Chatbot")

st.write("Ask me anything about AI, Python, or Machine Learning!")

questions = [
    "What is AI?",
    "What is Python?",
    "What is Machine Learning?",
    "What is Streamlit?",
    "What is Deep Learning?"
]

answers = [
    "AI means Artificial Intelligence.",
    "Python is a programming language.",
    "Machine Learning is a subset of AI.",
    "Streamlit is used to build web apps in Python.",
    "Deep Learning uses neural networks."
]

user_input = st.chat_input("Type your question here...")

if user_input:

    st.chat_message("user").write(user_input)

    all_questions = questions + [user_input]

    cv = CountVectorizer()
    vectors = cv.fit_transform(all_questions).toarray()

    similarity = cosine_similarity([vectors[-1]], vectors[:-1])

    index = similarity.argmax()

    response = answers[index]

    st.chat_message("assistant").write(response)