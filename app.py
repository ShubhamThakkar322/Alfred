import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from agent_config import master_agent

from voice.stt import speech_to_text
from voice.tts import speak
from voice.audio_utils import normalize_text

# ---------------------------------------------------
# ENV
# ---------------------------------------------------
load_dotenv()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_KEY:
    st.error("GEMINI_API_KEY missing")
    st.stop()

# ---------------------------------------------------
# UI CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="AgentBotV2 – Voice AI")
st.header("🤖 AgentBotV2 – Voice Assistant")
st.caption("Type or say 'Alfred' to talk 🎙️")

# ---------------------------------------------------
# SESSION
# ---------------------------------------------------
if "flow_messages" not in st.session_state:
    st.session_state.flow_messages = [
        AIMessage(content="Hello! Say 'Alfred' or type to begin.")
    ]

# ---------------------------------------------------
# AGENT
# ---------------------------------------------------
def get_agent_response(text):
    result = master_agent.invoke({"input": text})
    reply = result["output"]
    st.session_state.flow_messages.append(AIMessage(content=reply))
    return reply

# ---------------------------------------------------
# DISPLAY HISTORY
# ---------------------------------------------------
for msg in st.session_state.flow_messages:
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(msg.content)

# ---------------------------------------------------
# VOICE BUTTON
# ---------------------------------------------------
st.divider()
if st.button("🎙️ Speak to Alfred"):
    with st.spinner("Listening..."):
        spoken_text = speech_to_text(duration=5)

    if spoken_text:
        clean_text = normalize_text(spoken_text)

        # Wake word check
        if "alfred" not in clean_text:
            st.warning("Say 'Alfred' to activate assistant.")
        else:
            user_text = spoken_text.replace("Alfred", "").strip()

            st.session_state.flow_messages.append(
                HumanMessage(content=user_text)
            )

            with st.chat_message("user"):
                st.markdown(user_text)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = get_agent_response(user_text)
                    st.markdown(response)
                    speak(response)
    else:
        st.error("Could not understand audio")

# ---------------------------------------------------
# TEXT INPUT
# ---------------------------------------------------
if prompt := st.chat_input("Type here..."):
    st.session_state.flow_messages.append(HumanMessage(content=prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = get_agent_response(prompt)
        st.markdown(response)
        speak(response)

# How to run
# streamlit run app.py
