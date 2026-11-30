import os
import sqlite3
from datetime import datetime
from io import BytesIO
import base64

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS
from streamlit_mic_recorder import speech_to_text


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FassalBot",
    page_icon="🌾",
    layout="wide"
)

load_dotenv()

DB_NAME = "fassalbot.db"
TEXT_MODEL = "openai/gpt-oss-20b"
VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    "meta-llama/llama-4-scout-17b-16e-instruct"
)

LANGUAGES = {
    "English": "English",
    "Hindi": "Hindi",
    "Gujarati": "Gujarati"
}

GTTS_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Gujarati": "gu"
}


# =========================================================
# 2. DATABASE
# =========================================================

def initialize_database():
    with sqlite3.connect(DB_NAME) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                question TEXT,
                answer TEXT,
                language TEXT,
                crop TEXT,
                stage TEXT,
                problem TEXT,
                photo_uploaded INTEGER
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS farmer_profile (
                id INTEGER PRIMARY KEY,
                farmer_name TEXT,
                village TEXT,
                district TEXT,
                state TEXT,
                farm_size REAL,
                farm_unit TEXT,
                crops TEXT
            )
        """)


def save_conversation(chat):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            INSERT INTO conversations (
                created_at, question, answer, language,
                crop, stage, problem, photo_uploaded
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            chat["created_at"],
            chat["question"],
            chat["answer"],
            chat["language"],
            chat["crop"],
            chat["stage"],
            chat["problem"],
            chat["photo_uploaded"]
        ))


def load_conversations():
    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT * FROM conversations
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def clear_conversations():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("DELETE FROM conversations")


def save_farmer_profile(profile):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO farmer_profile (
                id, farmer_name, village, district,
                state, farm_size, farm_unit, crops
            )
            VALUES (1, ?, ?, ?, ?, ?, ?, ?)
        """, (
            profile["farmer_name"],
            profile["village"],
            profile["district"],
            profile["state"],
            profile["farm_size"],
            profile["farm_unit"],
            profile["crops"]
        ))


def load_farmer_profile():
    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("""
            SELECT * FROM farmer_profile
            WHERE id = 1
        """).fetchone()

    return dict(row) if row else None


initialize_database()


# =========================================================
# 3. SESSION STATE
# =========================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = load_conversations()

if "selected_question" not in st.session_state:
    st.session_state.selected_question = ""

if "latest_answer" not in st.session_state:
    st.session_state.latest_answer = ""

if "latest_language" not in st.session_state:
    st.session_state.latest_language = "English"


# =========================================================
# 4. FARMER-FRIENDLY STYLING
# =========================================================

st.markdown("""
<style>
    .main {
        background-color: #f7fbf4;
    }

    h1, h2, h3 {
        color: #245c32;
    }

    .stButton button {
        border-radius: 10px;
        font-weight: bold;
    }

    .welcome-box {
    background-color: #e9f5e8;
    color: #245c32 !important;
    padding: 20px;
    border-radius: 15px;
    border-left: 5px solid #39834a;
}

.welcome-box h3,
.welcome-box p {
    color: #245c32 !important;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. FARMING KNOWLEDGE
# =========================================================

CROP_INFORMATION = {
    "Wheat": """
        Wheat grows best in cool weather.
        It needs well-drained soil and suitable irrigation.
        Monitor the crop regularly for rust and other diseases.
    """,

    "Rice": """
        Rice generally requires adequate water and warm conditions.
        Maintain suitable field water levels.
        Monitor for pests, weeds and leaf-related diseases.
    """,

    "Cotton": """
        Cotton needs warm weather and good sunlight.
        Monitor regularly for sucking pests and bollworm damage.
        Avoid unnecessary pesticide applications.
    """,

    "Groundnut": """
        Groundnut grows well in loose, well-drained soil.
        Avoid waterlogging.
        Check leaves and pods regularly for signs of disease.
    """,

    "Maize": """
        Maize needs good sunlight and appropriate soil moisture.
        Keep the field free from excessive weeds.
        Monitor for stem and leaf damage.
    """
}


# =========================================================
# 6. GROQ CONNECTION
# =========================================================

def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    return Groq(api_key=api_key)


# =========================================================
# 7. AI RESPONSE FUNCTION
# =========================================================

def get_ai_response(
    question,
    language,
    crop,
    stage,
    problem,
    farmer_profile
):
    client = get_groq_client()

    if client is None:
        return (
            "Groq API key is missing. Please add GROQ_API_KEY "
            "to your .env file and restart FassalBot."
        )

    farmer_details = ""

    if farmer_profile:
        farmer_details = f"""
        Farmer name: {farmer_profile.get('farmer_name', '')}
        Village: {farmer_profile.get('village', '')}
        District: {farmer_profile.get('district', '')}
        State: {farmer_profile.get('state', '')}
        Farm size: {farmer_profile.get('farm_size', '')}
        Crops: {farmer_profile.get('crops', '')}
        """

    prompt = f"""
    You are FassalBot, a friendly farming assistant
    helping Indian farmers access farming information.

    Answer in {language}.

    Farmer information:
    {farmer_details}

    Selected crop: {crop}
    Crop stage: {stage}
    Reported problem: {problem}

    Farmer's question:
    {question}

    Instructions:
    1. Use simple, clear and farmer-friendly language.
    2. Give practical, step-by-step guidance.
    3. Do not invent facts or guarantee results.
    4. Never invent pesticide or fertilizer doses.
    5. Do not recommend unsafe chemical mixtures.
    6. For serious crop problems, recommend consulting
       a local agriculture officer or qualified expert.
    7. Mention when more information is needed.
    8. Keep the answer easy to understand.
    """

    try:
        response = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are FassalBot, a safe and helpful farming assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.4,
            max_tokens=1200
        )

        return response.choices[0].message.content

    except Exception as error:
        return (
            "Sorry, FassalBot could not connect to the AI service. "
            "Please check your internet connection and API settings. "
            f"\n\nTechnical detail: {error}"
        )


# =========================================================
# 8. TEXT-TO-SPEECH
# =========================================================

def generate_speech(text, language):
    try:
        audio_buffer = BytesIO()

        tts = gTTS(
            text=text,
            lang=GTTS_LANGUAGES.get(language, "en")
        )

        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)

        return audio_buffer

    except Exception:
        return None


# =========================================================
# 9. SIDEBAR
# =========================================================

with st.sidebar:
    st.title("🌾 FassalBot")

    st.caption("Your Smart Farming Companion")

    st.divider()

    st.subheader("🌍 Language")

    selected_language = st.selectbox(
        "Choose your language",
        list(LANGUAGES.keys())
    )

    st.divider()

    st.subheader("📊 Your FassalBot")

    st.metric(
        "Saved conversations",
        len(st.session_state.chat_history)
    )

    profile = load_farmer_profile()

    if profile:
        st.success("Farmer profile saved")
    else:
        st.info("Create your farmer profile below.")

    st.divider()

    st.caption("Made to make farming information easier to access.")


# =========================================================
# 10. WELCOME DASHBOARD
# =========================================================

st.title("🌾 FassalBot")

st.subheader("Your Smart Farming Companion")

st.markdown("""
<div class="welcome-box">
    <h3>👨‍🌾 Namaste, Farmer!</h3>
    <p>Ask farming questions in your own language.</p>
    <p>🎤 Speak your question</p>
    <p>⌨️ Type your problem</p>
    <p>📸 Upload a crop photograph</p>
    <p>🤖 Receive AI-powered guidance</p>
    <p>🔊 Listen to the answer</p>
    <p>📚 Review previous conversations</p>
</div>
""", unsafe_allow_html=True)

st.divider()


# =========================================================
# 11. FARMER PROFILE
# =========================================================

st.header("👨‍🌾 Farmer Profile")

existing_profile = load_farmer_profile()

with st.expander("Create or update your farmer profile"):

    with st.form("farmer_profile_form"):

        farmer_name = st.text_input(
            "Farmer name",
            value=existing_profile["farmer_name"] if existing_profile else ""
        )

        village = st.text_input(
            "Village",
            value=existing_profile["village"] if existing_profile else ""
        )

        district = st.text_input(
            "District",
            value=existing_profile["district"] if existing_profile else ""
        )

        state = st.text_input(
            "State",
            value=existing_profile["state"] if existing_profile else "Gujarat"
        )

        farm_size = st.number_input(
            "Farm size",
            min_value=0.0,
            value=float(existing_profile["farm_size"]) if existing_profile else 0.0,
            step=0.5
        )

        farm_unit = st.selectbox(
            "Farm size unit",
            ["Acre", "Hectare", "Bigha"]
        )

        crops = st.text_input(
            "Crops you grow",
            value=existing_profile["crops"] if existing_profile else "",
            placeholder="Example: Wheat, Cotton, Groundnut"
        )

        save_profile_button = st.form_submit_button(
            "💾 Save Farmer Profile"
        )

        if save_profile_button:

            new_profile = {
                "farmer_name": farmer_name,
                "village": village,
                "district": district,
                "state": state,
                "farm_size": farm_size,
                "farm_unit": farm_unit,
                "crops": crops
            }

            save_farmer_profile(new_profile)

            st.success("Farmer profile saved successfully! 🎉")
            st.rerun()


# =========================================================
# 12. CROP INFORMATION GUIDE
# =========================================================

st.divider()
st.header("🌱 Crop Information Guide")

selected_crop_info = st.selectbox(
    "Choose a crop",
    list(CROP_INFORMATION.keys())
)

st.info(CROP_INFORMATION[selected_crop_info])


# =========================================================
# 13. CROP PROBLEM ASSISTANT
# =========================================================

st.divider()
st.header("🩺 Crop Problem Assistant")

col1, col2 = st.columns(2)

with col1:
    crop = st.selectbox(
        "Select your crop",
        [
            "Not selected",
            "Wheat",
            "Rice",
            "Cotton",
            "Groundnut",
            "Maize",
            "Other"
        ]
    )

with col2:
    crop_stage = st.selectbox(
        "Select crop stage",
        [
            "Not sure",
            "Sowing",
            "Germination",
            "Vegetative growth",
            "Flowering",
            "Fruiting",
            "Harvesting"
        ]
    )

problem = st.selectbox(
    "What problem are you facing?",
    [
        "Not selected",
        "Yellow leaves",
        "Spots on leaves",
        "Insects or pests",
        "Slow growth",
        "Drying plants",
        "Water-related problem",
        "Other"
    ]
)


# =========================================================
# 14. PHOTO UPLOAD
# =========================================================

st.divider()
st.header("📸 Crop Photo Assistant")

uploaded_photo = st.file_uploader(
    "Upload a clear photo of your crop",
    type=["jpg", "jpeg", "png"]
)

if uploaded_photo:

    st.image(
        uploaded_photo,
        caption="Uploaded crop photograph",
        use_container_width=True
    )

    if st.button("🔍 Analyze Crop Photo"):

        client = get_groq_client()

        if client is None:
            st.error(
                "Groq API key is missing. Please configure your .env file."
            )

        else:
            try:
                image_bytes = uploaded_photo.getvalue()

                encoded_image = base64.b64encode(
                    image_bytes
                ).decode("utf-8")

                image_type = uploaded_photo.type

                image_data_url = (
                    f"data:{image_type};base64,{encoded_image}"
                )

                with st.spinner("Analyzing your crop photograph..."):

                    response = client.chat.completions.create(
                        model=VISION_MODEL,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": (
                                            "Look at this crop photograph. "
                                            "Describe only visible symptoms. "
                                            "Give possible explanations, "
                                            "mention uncertainty, and suggest "
                                            "safe next steps. Do not invent "
                                            "chemical doses. Reply in "
                                            f"{selected_language}."
                                        )
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": image_data_url
                                        }
                                    }
                                ]
                            }
                        ],
                        temperature=0.3,
                        max_tokens=1000
                    )

                photo_answer = response.choices[0].message.content

                st.subheader("🌿 Photo Analysis")
                st.write(photo_answer)

                st.caption(
                    "AI photo analysis is only an initial suggestion. "
                    "Confirm serious problems with a local agriculture expert."
                )

            except Exception as error:
                st.error(
                    "Photo analysis could not be completed. "
                    "Check whether your selected Groq vision model is available."
                )
                st.caption(f"Technical detail: {error}")


# =========================================================
# 15. VOICE INPUT
# =========================================================

st.divider()
st.header("🎤 Ask FassalBot by Voice")

st.write("Press the microphone button and speak your question.")

try:
    voice_question = speech_to_text(
        language=GTTS_LANGUAGES.get(selected_language, "en"),
        start_prompt="🎤 Start speaking",
        stop_prompt="⏹️ Stop recording",
        just_once=True,
        use_container_width=True,
        key="fassalbot_voice"
    )

    if voice_question:
        st.session_state.selected_question = voice_question
        st.success("Voice question received!")
        st.write(voice_question)

except Exception as error:
    st.warning(
        "Voice input is currently unavailable. "
        "You can type your question below."
    )


# =========================================================
# 16. QUICK QUESTIONS
# =========================================================

st.divider()
st.header("💡 Quick Farming Questions")

quick_questions = [
    "How can I improve soil health?",
    "How do I identify common crop diseases?",
    "How can I save water during irrigation?",
    "What should I check before sowing?",
]

quick_columns = st.columns(2)

for index, quick_question in enumerate(quick_questions):

    with quick_columns[index % 2]:

        if st.button(
            quick_question,
            key=f"quick_{index}",
            use_container_width=True
        ):
            st.session_state.selected_question = quick_question


# =========================================================
# 17. TYPE YOUR QUESTION
# =========================================================

st.divider()
st.header("⌨️ Ask Your Farming Question")

question = st.text_area(
    "Write your question here",
    value=st.session_state.selected_question,
    placeholder="Example: My cotton leaves are turning yellow. What should I do?",
    height=120,
    key="question_input"
)

if st.button(
    "🤖 Ask FassalBot",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter or speak a question first.")

    else:

        farmer_profile = load_farmer_profile()

        with st.spinner("FassalBot is preparing your answer..."):

            answer = get_ai_response(
                question=question,
                language=selected_language,
                crop=crop,
                stage=crop_stage,
                problem=problem,
                farmer_profile=farmer_profile
            )

        new_chat = {
            "created_at": datetime.now().strftime(
                "%d-%m-%Y %I:%M %p"
            ),
            "question": question,
            "answer": answer,
            "language": selected_language,
            "crop": crop,
            "stage": crop_stage,
            "problem": problem,
            "photo_uploaded": 1 if uploaded_photo else 0
        }

        save_conversation(new_chat)

        st.session_state.chat_history.insert(0, new_chat)
        st.session_state.latest_answer = answer
        st.session_state.latest_language = selected_language
        st.session_state.selected_question = ""

        st.rerun()


# =========================================================
# 18. LATEST AI ANSWER
# =========================================================

if st.session_state.latest_answer:

    st.divider()
    st.header("🌿 FassalBot's Answer")

    st.write(st.session_state.latest_answer)

    if st.button("🔊 Listen to Answer"):

        with st.spinner("Preparing audio..."):

            audio = generate_speech(
                st.session_state.latest_answer,
                st.session_state.latest_language
            )

        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.warning(
                "Could not generate audio. Please check your internet connection."
            )


# =========================================================
# 19. PERMANENT CHAT HISTORY
# =========================================================

st.divider()
st.header("📚 Previous Conversations")

history = load_conversations()

if history:

    st.caption(
        f"You have {len(history)} saved conversations."
    )

    for index, chat in enumerate(history):

        with st.expander(
            f"💬 {chat['question'][:80]} — {chat['created_at']}"
        ):

            st.markdown("**Your question:**")
            st.write(chat["question"])

            st.markdown("**FassalBot's answer:**")
            st.write(chat["answer"])

            st.caption(
                f"Language: {chat['language']} | "
                f"Crop: {chat['crop']} | "
                f"Stage: {chat['stage']} | "
                f"Problem: {chat['problem']}"
            )

    if st.button("🗑️ Clear All Conversation History"):

        clear_conversations()
        st.session_state.chat_history = []
        st.session_state.latest_answer = ""

        st.success("Conversation history cleared.")
        st.rerun()

else:

    st.info(
        "No conversations yet. Ask FassalBot your first question!"
    )


# =========================================================
# 20. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center;">
    <h3>🌾 FassalBot</h3>
    <p>Your Smart Farming Companion</p>
    <p>Making farming information easier to access for everyone.</p>
    <p>🇮🇳 Built with care for Indian farmers.</p>
</div>
""", unsafe_allow_html=True)