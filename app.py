import streamlit as st
import os
from PIL import Image
from restoration_agent import RestorationAgent

# --- Page Config ---
st.set_page_config(
    page_title="Agentic Photo Restoration",
    page_icon="📸",
    layout="wide"
)

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_image_path" not in st.session_state:
    st.session_state.current_image_path = None

if "agent" not in st.session_state:
    with st.spinner("Initializing AI Agent & Loading Models... (This takes a minute)"):
        try:
            st.session_state.agent = RestorationAgent()
            st.success("Agent Ready!")
        except Exception as e:
            st.error(f"Failed to initialize agent: {e}")
            st.stop()

# --- Sidebar: Controls & Upload ---
with st.sidebar:
    st.title("📸 Restoration Lab")
    st.markdown("Upload an old photo and tell the AI how to fix it.")
    
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        # Save the uploaded file to disk so the tools can read it
        os.makedirs("temp_uploads", exist_ok=True)
        file_path = os.path.join("temp_uploads", uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Only update if it's a new file
        if st.session_state.current_image_path != file_path:
            st.session_state.current_image_path = file_path
            # Add a system message to chat
            st.session_state.messages.append({"role": "system", "content": f"Image uploaded: {uploaded_file.name}"})
    
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.experimental_rerun()

# --- Main Layout ---

col1, col2 = st.columns([1, 1])

# Left Column: Image Display
with col1:
    st.subheader("Current Image Workspace")
    if st.session_state.current_image_path and os.path.exists(st.session_state.current_image_path):
        image = Image.open(st.session_state.current_image_path)
        st.image(image, caption=os.path.basename(st.session_state.current_image_path), use_column_width=True)
    else:
        st.info("Upload an image to get started.")

# Right Column: Chat Interface
with col2:
    st.subheader("Agent Chat")
    
    # Display Chat History
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(msg["content"])
            elif msg["role"] == "assistant":
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(msg["content"])
            elif msg["role"] == "system":
                with st.expander("ℹ️ System Info"):
                    st.caption(msg['content'])

    # Chat Input
    if prompt := st.chat_input("Ask to fix, colorize, or upscale..."):
        # 1. Display User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        # 2. Get Agent Response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking & Processing..."):
                response_text, new_image_path = st.session_state.agent.process_message(
                    prompt, 
                    st.session_state.current_image_path
                )
                
                st.markdown(response_text)
                
                # 3. Update State if Image Changed
                if new_image_path:
                    st.session_state.current_image_path = new_image_path
                    st.success(f"Image updated! Saved to: {new_image_path}")
                    # Force a rerun to update the image on the left
                    st.experimental_rerun()

        # 4. Save Agent Message to History
        st.session_state.messages.append({"role": "assistant", "content": response_text})