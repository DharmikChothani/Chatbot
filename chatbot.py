import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="AI Chat Assistant", page_icon="🤖")
st.title("🤖 Chat with Qwen ")

# Cache the model initialization so it doesn't reload on every single message
@st.cache_resource
def load_model():
    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="text-generation"
    )
    return ChatHuggingFace(llm=llm)

model = load_model()

# Initialize the chat history in Streamlit's session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content='You are a helpful AI assistant')
    ]

# Render the existing chat history to the UI
for msg in st.session_state.chat_history:
    # We skip displaying the SystemMessage to the user
    if isinstance(msg, SystemMessage):
        continue
    
    # Determine the role for the avatar
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    
    # Display the message
    with st.chat_message(role):
        st.markdown(msg.content)

# Handle new user input
if user_input := st.chat_input("Type your message here..."):
    
    # 1. Save user input to session state
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    
    # 2. Display the user's message in the UI immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # 3. Generate and stream the AI's response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # model.stream() allows the text to appear chunk by chunk
        for chunk in model.stream(st.session_state.chat_history):
            full_response += chunk.content
            # Add a blinking cursor to simulate typing
            message_placeholder.markdown(full_response + "▌")
            
        # Update placeholder with the final complete response (no cursor)
        message_placeholder.markdown(full_response)
        
    # 4. Save the AI's final response to session state
    st.session_state.chat_history.append(AIMessage(content=full_response))