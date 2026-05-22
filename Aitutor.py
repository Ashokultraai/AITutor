# AItutor_autogen.py
"""
AI Tutor with AutoGen v0.2 – True Multi-Agent Architecture
============================================================
This version makes proper use of AutoGen's multi-agent collaboration:

  ┌─────────────────────────────────────────────────────────┐
  │                     GroupChat                           │
  │                                                         │
  │  OrchestratorAgent  ──routes──►  ExplainerAgent        │
  │         │                        SummarizerAgent        │
  │         │                        FlashcardAgent         │
  │         └──reviews via──►        QuizAgent              │
  │                                  CriticAgent            │
  └─────────────────────────────────────────────────────────┘
  UserProxyAgent (no human input, no code execution)

Key AutoGen features used
--------------------------
  • GroupChat  – all agents share a single conversation thread
  • GroupChatManager – orchestrates speaker selection
  • OrchestratorAgent – custom system_message drives routing logic;
    it delegates to the right specialist, then calls the CriticAgent
  • CriticAgent – reviews every specialist reply for quality & accuracy
    before the final answer is returned to the UI
  • Custom speaker_selection_method – deterministic routing based on
    OrchestratorAgent's delegation tokens, falling back to LLM selection

Requirements
------------
  pip install pyautogen streamlit python-dotenv openai

Environment
-----------
  OPENAI_API_KEY=<your key>   (in .env or shell)
"""

import streamlit as st
from dotenv import load_dotenv
import os
import json
import re
import autogen
from autogen import GroupChat, GroupChatManager

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

LLM_CONFIG = {
    "config_list": [
        {
            "model": "gpt-4o-mini",
            "api_key": os.getenv("OPENAI_API_KEY"),
        }
    ],
    "temperature": 0.7,
    "timeout": 120,
}

LLM_CONFIG_PRECISE = {**LLM_CONFIG, "temperature": 0.3}
LLM_CONFIG_CREATIVE = {**LLM_CONFIG, "temperature": 0.9}

EXPLANATION_LEVELS = {
    1: "like I'm 5 years old – use very simple words and fun analogies",
    2: "like I'm 10 years old – keep it simple but a bit more detailed",
    3: "like a high school student – introduce proper terminology",
    4: "like a college student – include nuance and technical depth",
    5: "like an expert in the field – be precise, rigorous, and comprehensive",
}

LANGUAGES = [
    "English", "Spanish", "French", "German", "Chinese",
    "Hindi", "Tamil", "Japanese", "Korean", "Arabic",
    "Portuguese", "Russian", "Italian", "Dutch",
]

# Delegation tokens the OrchestratorAgent emits so we can do deterministic routing
DELEGATE_TOKENS = {
    "ExplainerAgent":   ">>DELEGATE:EXPLAINER<<",
    "SummarizerAgent":  ">>DELEGATE:SUMMARIZER<<",
    "FlashcardAgent":   ">>DELEGATE:FLASHCARD<<",
    "QuizAgent":        ">>DELEGATE:QUIZ<<",
    "CriticAgent":      ">>DELEGATE:CRITIC<<",
}

# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def _build_agents(language: str) -> dict[str, autogen.ConversableAgent]:
    """
    Instantiate all agents fresh for each request.
    Returns a dict keyed by agent name.
    """

    # ── UserProxy ────────────────────────────────────────────────────────────
    user_proxy = autogen.UserProxyAgent(
        name="UserProxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,   # never auto-replies; just seeds the chat
        code_execution_config=False,
        is_termination_msg=lambda msg: "TERMINATE" in (msg.get("content", "") or ""),
    )

    # ── OrchestratorAgent ────────────────────────────────────────────────────
    orchestrator = autogen.AssistantAgent(
        name="OrchestratorAgent",
        llm_config=LLM_CONFIG_PRECISE,
        system_message=(
            "You are the OrchestratorAgent – the router and coordinator for an AI "
            "tutoring system. The conversation is in {lang}.\n\n"
            "Your job:\n"
            "1. Read the user's structured request (it will specify a TASK type).\n"
            "2. Emit exactly ONE delegation token on its own line to hand off to the "
            "   right specialist:\n"
            "     {exp}  → ExplainerAgent\n"
            "     {summ} → SummarizerAgent\n"
            "     {flash}→ FlashcardAgent\n"
            "     {quiz} → QuizAgent\n"
            "3. After the specialist replies, emit {crit} to ask CriticAgent to "
            "   review and improve the specialist's output.\n"
            "4. After CriticAgent replies, emit the final, improved answer and then "
            "   end with TERMINATE on its own line.\n\n"
            "Do NOT answer the user's question yourself – always delegate first."
        ).format(
            lang=language,
            exp=DELEGATE_TOKENS["ExplainerAgent"],
            summ=DELEGATE_TOKENS["SummarizerAgent"],
            flash=DELEGATE_TOKENS["FlashcardAgent"],
            quiz=DELEGATE_TOKENS["QuizAgent"],
            crit=DELEGATE_TOKENS["CriticAgent"],
        ),
    )

    # ── ExplainerAgent ───────────────────────────────────────────────────────
    explainer = autogen.AssistantAgent(
        name="ExplainerAgent",
        llm_config=LLM_CONFIG,
        system_message=(
            f"You are an expert AI Tutor. Explain concepts clearly in {language}. "
            "Match your explanation exactly to the requested complexity level. "
            "Use examples, analogies, and step-by-step breakdowns. "
            "Produce a complete, self-contained explanation with no follow-up questions. "
            "Do NOT include TERMINATE – the OrchestratorAgent controls conversation flow."
        ),
    )

    # ── SummarizerAgent ──────────────────────────────────────────────────────
    summarizer = autogen.AssistantAgent(
        name="SummarizerAgent",
        llm_config=LLM_CONFIG_PRECISE,
        system_message=(
            f"You are a world-class text summarizer. Compress text in {language} to "
            "the requested percentage while preserving every key idea. "
            "Output only the summary – no preamble, no commentary. "
            "Do NOT include TERMINATE."
        ),
    )

    # ── FlashcardAgent ───────────────────────────────────────────────────────
    flashcard = autogen.AssistantAgent(
        name="FlashcardAgent",
        llm_config=LLM_CONFIG_CREATIVE,
        system_message=(
            f"You are a study-card generator. Produce flashcards in {language}. "
            "Return ONLY a valid JSON array – no markdown fences, no extra text:\n"
            '[{"question": "...", "answer": "..."}, ...]\n'
            "Do NOT include TERMINATE."
        ),
    )

    # ── QuizAgent ────────────────────────────────────────────────────────────
    quiz = autogen.AssistantAgent(
        name="QuizAgent",
        llm_config=LLM_CONFIG,
        system_message=(
            f"You are a quiz master. Generate multiple-choice quizzes in {language}. "
            "Return ONLY a valid JSON object – no markdown fences:\n"
            '{"questions": [{"question": "...", "options": ["A. ...", "B. ...", '
            '"C. ...", "D. ..."], "correct": "A"}]}\n'
            "The 'correct' field must contain only the letter (A/B/C/D). "
            "Do NOT include TERMINATE."
        ),
    )

    # ── CriticAgent ──────────────────────────────────────────────────────────
    critic = autogen.AssistantAgent(
        name="CriticAgent",
        llm_config=LLM_CONFIG_PRECISE,
        system_message=(
            f"You are a CriticAgent. Review the specialist's output in {language} for:\n"
            "  • Accuracy and factual correctness\n"
            "  • Completeness relative to the user's request\n"
            "  • Clarity and appropriate complexity level\n"
            "  • Correct JSON structure (for FlashcardAgent / QuizAgent outputs)\n\n"
            "If the output is good, reply with: APPROVED: <output verbatim>\n"
            "If it needs improvement, reply with: IMPROVED: <your corrected version>\n"
            "Do NOT include TERMINATE."
        ),
    )

    return {
        "user_proxy": user_proxy,
        "OrchestratorAgent": orchestrator,
        "ExplainerAgent": explainer,
        "SummarizerAgent": summarizer,
        "FlashcardAgent": flashcard,
        "QuizAgent": quiz,
        "CriticAgent": critic,
    }


# ---------------------------------------------------------------------------
# Custom speaker selection (deterministic token-based routing)
# ---------------------------------------------------------------------------

def _make_speaker_selector(agents_by_name: dict):
    """
    Returns a callable that GroupChatManager uses to pick the next speaker.

    Routing logic:
      • If the last message contains a delegation token → route to that agent
      • Otherwise fall back to AutoGen's default LLM-based selection
    """
    token_to_name = {v: k for k, v in DELEGATE_TOKENS.items()}

    def selector(last_speaker: autogen.ConversableAgent,
                 groupchat: GroupChat) -> autogen.ConversableAgent:
        last_msg = groupchat.messages[-1].get("content", "") or ""
        for token, agent_name in token_to_name.items():
            if token in last_msg:
                return agents_by_name[agent_name]
        # Default: let the OrchestratorAgent drive
        return agents_by_name["OrchestratorAgent"]

    return selector


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def _run_group_chat(task_message: str, language: str) -> str:
    """
    Spin up a fresh GroupChat for one request, run it, and return the final
    content produced by the CriticAgent (stripped of prefixes and tokens).
    """
    agents = _build_agents(language)
    user_proxy = agents.pop("user_proxy")
    agent_list = list(agents.values())

    groupchat = GroupChat(
        agents=[user_proxy] + agent_list,
        messages=[],
        max_round=10,           # Orchestrator → Specialist → Critic → Orchestrator → done
        speaker_selection_method=_make_speaker_selector(agents),
    )

    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=LLM_CONFIG_PRECISE,
        is_termination_msg=lambda msg: "TERMINATE" in (msg.get("content", "") or ""),
    )

    user_proxy.initiate_chat(
        manager,
        message=task_message,
        clear_history=True,
    )

    # Extract the last substantive reply (CriticAgent or Orchestrator's final)
    for msg in reversed(groupchat.messages):
        content = msg.get("content", "") or ""
        if msg.get("name") in ("CriticAgent", "OrchestratorAgent") and content.strip():
            # Strip delegation tokens, APPROVED/IMPROVED prefix, TERMINATE
            content = re.sub(r">>DELEGATE:[A-Z]+<<", "", content)
            content = re.sub(r"^(APPROVED|IMPROVED):\s*", "", content, flags=re.MULTILINE)
            content = content.replace("TERMINATE", "").strip()
            if content:
                return content

    return "No response generated. Please try again."


# ---------------------------------------------------------------------------
# Public API (called by Streamlit tabs)
# ---------------------------------------------------------------------------

def explain_concept(concept: str, level: int, language: str = "English") -> str:
    level_desc = EXPLANATION_LEVELS.get(level, "clearly and concisely")
    message = (
        f"TASK: EXPLAIN\n"
        f"Concept: {concept}\n"
        f"Level: {level_desc}\n"
        f"Language: {language}\n\n"
        f"OrchestratorAgent: please delegate to ExplainerAgent, then have "
        f"CriticAgent review the result."
    )
    return _run_group_chat(message, language)


def summarize_text(text: str, compression_ratio: float,
                   language: str = "English") -> str:
    ratio_pct = int(max(0.1, min(compression_ratio, 0.8)) * 100)
    message = (
        f"TASK: SUMMARIZE\n"
        f"Target length: {ratio_pct}% of original\n"
        f"Language: {language}\n\n"
        f"Text to summarize:\n{text}\n\n"
        f"OrchestratorAgent: please delegate to SummarizerAgent, then have "
        f"CriticAgent review the result."
    )
    return _run_group_chat(message, language)


def generate_flashcards(topic: str, num_cards: int,
                        language: str = "English") -> list[dict]:
    message = (
        f"TASK: FLASHCARDS\n"
        f"Topic: {topic}\n"
        f"Number of cards: {num_cards}\n"
        f"Language: {language}\n\n"
        f"OrchestratorAgent: please delegate to FlashcardAgent (must return valid "
        f"JSON array), then have CriticAgent verify the JSON and content."
    )
    raw = _run_group_chat(message, language)
    return _parse_flashcards(raw)


def create_quiz(topic: str, difficulty: int, num_questions: int,
                language: str = "English") -> dict:
    level_desc = EXPLANATION_LEVELS.get(difficulty, "at an intermediate level")
    message = (
        f"TASK: QUIZ\n"
        f"Topic: {topic}\n"
        f"Difficulty: {level_desc}\n"
        f"Number of questions: {num_questions}\n"
        f"Language: {language}\n\n"
        f"OrchestratorAgent: please delegate to QuizAgent (must return valid JSON "
        f"object with 'questions' array), then have CriticAgent verify the JSON."
    )
    raw = _run_group_chat(message, language)
    return _parse_quiz(raw)


# ---------------------------------------------------------------------------
# JSON parsers (robust, shared)
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> str:
    """Strip markdown fences and return the inner JSON string."""
    if "```" in raw:
        if "```json" in raw:
            return raw.split("```json")[-1].split("```")[0].strip()
        return raw.split("```")[1].split("```")[0].strip()
    return raw.strip()


def _parse_flashcards(raw: str) -> list[dict]:
    try:
        cards = json.loads(_extract_json(raw))
        if isinstance(cards, list) and all(
            isinstance(c, dict) and "question" in c and "answer" in c for c in cards
        ):
            return cards
    except (json.JSONDecodeError, IndexError):
        pass
    return [{"question": "Error", "answer": "Failed to parse flashcards. Please try again."}]


def _parse_quiz(raw: str) -> dict:
    try:
        quiz = json.loads(_extract_json(raw))
        if "questions" in quiz and isinstance(quiz["questions"], list):
            return quiz
    except (json.JSONDecodeError, IndexError):
        pass
    return {"error": "Failed to parse quiz. Please try again."}


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="AI Tutor – AutoGen Multi-Agent",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem; font-weight: bold;
            text-align: center; color: #1f77b4; margin-bottom: 0.5rem;
        }
        .sub-header { text-align: center; color: #666; margin-bottom: 2rem; }
        .agent-badge {
            display: inline-block; padding: 2px 10px; border-radius: 12px;
            font-size: 0.78rem; font-weight: 600; margin: 2px;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
        .stTabs [data-baseweb="tab"] { font-size: 1.1rem; font-weight: 600; }
        </style>
    """, unsafe_allow_html=True)

    # Session state
    for key, default in [
        ("quiz_data", None),
        ("quiz_answers", {}),
        ("quiz_submitted", False),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🎓 AI Tutor Settings")
        selected_language = st.selectbox(
            "🌍 Select Language", LANGUAGES, index=0,
            help="All agents will respond in this language",
        )
        st.divider()
        st.markdown("### ⚙️ Model Info")
        st.info(
            "**Model:** gpt-4o-mini\n\n"
            "**Framework:** AutoGen v0.2\n\n"
            "**Provider:** OpenAI"
        )
        st.divider()
        with st.expander("🤖 Multi-Agent Architecture", expanded=True):
            st.markdown("""
            **6 agents collaborate in a GroupChat**

            ```
            UserProxy
              └─► OrchestratorAgent (router)
                    ├─► ExplainerAgent
                    ├─► SummarizerAgent
                    ├─► FlashcardAgent
                    ├─► QuizAgent
                    └─► CriticAgent (reviewer)
            ```

            **Flow per request:**
            1. `UserProxy` seeds the GroupChat
            2. `OrchestratorAgent` reads the task & emits a delegation token
            3. Token-based router sends control to the right specialist
            4. Specialist produces output
            5. `OrchestratorAgent` calls `CriticAgent` to review/improve
            6. `OrchestratorAgent` returns the final answer with `TERMINATE`

            *All agents share one GroupChat message thread – true multi-agent collaboration.*
            """)

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown('<p class="main-header">🎓 AI Tutor</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Powered by AutoGen v0.2 GroupChat · 6 Collaborating Agents · OpenAI</p>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📚 Explain Concept",
        "📝 Summarize Text",
        "🎴 Flashcards",
        "❓ Quiz Me",
    ])

    # ── Tab 1: Explain Concept ───────────────────────────────────────────────
    with tab1:
        st.header("📚 Explain Any Concept")
        st.caption(
            "**Flow:** OrchestratorAgent → ExplainerAgent → CriticAgent → final answer"
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            concept_input = st.text_input(
                "Enter a concept or question:",
                placeholder="e.g., How does photosynthesis work?",
                key="concept_input",
            )
        with col2:
            level_input = st.slider(
                "Complexity Level", 1, 5, 3, key="level_slider",
                help="1 = Kid-friendly, 5 = Expert level",
            )
            level_labels = {
                1: "🧒 Age 5", 2: "👦 Age 10", 3: "🎓 High School",
                4: "🎯 College", 5: "🔬 Expert",
            }
            st.caption(level_labels[level_input])

        if st.button("🚀 Explain", type="primary", use_container_width=True, key="explain_btn"):
            if concept_input.strip():
                with st.spinner(
                    "GroupChat running: Orchestrator → ExplainerAgent → CriticAgent…"
                ):
                    result = explain_concept(concept_input, level_input, selected_language)
                st.markdown("### 💡 Explanation (reviewed by CriticAgent):")
                st.markdown(result)
                st.success("✅ Multi-agent explanation complete!")
            else:
                st.warning("⚠️ Please enter a concept or question first!")

    # ── Tab 2: Summarize Text ────────────────────────────────────────────────
    with tab2:
        st.header("📝 Summarize Long Text")
        st.caption(
            "**Flow:** OrchestratorAgent → SummarizerAgent → CriticAgent → final answer"
        )

        text_input = st.text_area(
            "Paste your text here:", height=250,
            placeholder="Enter or paste the text you want to summarize…",
            key="text_to_summarize",
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            compression_ratio = st.slider(
                "Compression Ratio", 0.1, 0.8, 0.3, 0.05,
                help="Lower = shorter summary (0.3 = 30% of original length)",
                key="compression_slider",
            )
        with col2:
            st.metric("Target Length", f"{int(compression_ratio * 100)}%")

        if st.button("🔍 Summarize", type="primary", use_container_width=True, key="summarize_btn"):
            if text_input.strip():
                with st.spinner(
                    "GroupChat running: Orchestrator → SummarizerAgent → CriticAgent…"
                ):
                    result = summarize_text(text_input, compression_ratio, selected_language)

                st.markdown("### 📄 Summary (reviewed by CriticAgent):")
                st.markdown(result)

                col1, col2, col3 = st.columns(3)
                orig_words = len(text_input.split())
                summ_words = len(result.split())
                actual_ratio = summ_words / orig_words if orig_words else 0
                with col1:
                    st.metric("Original Length", f"{orig_words} words")
                with col2:
                    st.metric("Summary Length", f"{summ_words} words")
                with col3:
                    st.metric("Actual Ratio", f"{int(actual_ratio * 100)}%")
                st.success("✅ Multi-agent summary complete!")
            else:
                st.warning("⚠️ Please paste some text first!")

    # ── Tab 3: Flashcards ────────────────────────────────────────────────────
    with tab3:
        st.header("🎴 Generate Study Flashcards")
        st.caption(
            "**Flow:** OrchestratorAgent → FlashcardAgent → CriticAgent (validates JSON) → cards"
        )

        col1, col2 = st.columns([3, 1])
        with col1:
            flashcard_topic = st.text_input(
                "Enter topic:",
                placeholder="e.g., World War II, Python Programming, Human Anatomy",
                key="flashcard_topic",
            )
        with col2:
            num_cards = st.number_input(
                "Number of cards", min_value=1, max_value=20, value=5, key="num_cards",
            )

        if st.button(
            "🎯 Generate Flashcards", type="primary",
            use_container_width=True, key="flashcard_btn",
        ):
            if flashcard_topic.strip():
                with st.spinner(
                    f"GroupChat running: Orchestrator → FlashcardAgent → CriticAgent…"
                ):
                    cards = generate_flashcards(flashcard_topic, num_cards, selected_language)

                if cards and cards[0].get("question") != "Error":
                    st.success(f"✅ Generated {len(cards)} flashcards (CriticAgent-approved)!")
                    st.markdown("### 📚 Your Flashcards:")
                    for i, card in enumerate(cards, 1):
                        label = card["question"][:60] + (
                            "…" if len(card["question"]) > 60 else ""
                        )
                        with st.expander(f"🎴 Card {i}: {label}"):
                            st.markdown("**❓ Question:**")
                            st.info(card["question"])
                            st.markdown("**✅ Answer:**")
                            st.success(card["answer"])
                else:
                    st.error(f"❌ {cards[0].get('answer', 'Failed to generate flashcards')}")
            else:
                st.warning("⚠️ Please enter a topic first!")

    # ── Tab 4: Quiz Me ───────────────────────────────────────────────────────
    with tab4:
        st.header("❓ Interactive Quiz")
        st.caption(
            "**Flow:** OrchestratorAgent → QuizAgent → CriticAgent (validates JSON) → quiz"
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            quiz_topic = st.text_input(
                "Quiz topic:", placeholder="e.g., Solar System, JavaScript Basics",
                key="quiz_topic",
            )
        with col2:
            quiz_difficulty = st.slider(
                "Difficulty", 1, 5, 3, key="quiz_difficulty",
                help="1 = Easy, 5 = Expert",
            )
        with col3:
            num_questions = st.number_input(
                "Questions", min_value=1, max_value=15, value=5, key="num_questions",
            )

        if st.button(
            "🎮 Start Quiz", type="primary", use_container_width=True, key="start_quiz_btn",
        ):
            if quiz_topic.strip():
                with st.spinner(
                    "GroupChat running: Orchestrator → QuizAgent → CriticAgent…"
                ):
                    quiz_data = create_quiz(
                        quiz_topic, quiz_difficulty, num_questions, selected_language
                    )

                if "error" not in quiz_data:
                    st.session_state.quiz_data = quiz_data
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.success("✅ Quiz created (CriticAgent-approved)! Answer below.")
                    st.rerun()
                else:
                    st.error(f"❌ {quiz_data['error']}")
            else:
                st.warning("⚠️ Please enter a quiz topic first!")

        if st.session_state.quiz_data:
            st.markdown("---")
            st.markdown("### 📝 Quiz Questions:")
            quiz_data = st.session_state.quiz_data

            if not st.session_state.quiz_submitted:
                for i, q in enumerate(quiz_data["questions"], 1):
                    st.markdown(f"#### Question {i}")
                    st.markdown(f"**{q['question']}**")
                    answer = st.radio(
                        f"Answer {i}:", q["options"], key=f"q_{i}",
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[i] = answer
                    st.markdown("")

                col1, col2, col3 = st.columns([1, 1, 1])
                with col2:
                    if st.button(
                        "✅ Submit Quiz", type="primary", use_container_width=True,
                    ):
                        st.session_state.quiz_submitted = True
                        st.rerun()
            else:
                score = 0
                total = len(quiz_data["questions"])
                st.markdown("### 🎯 Quiz Results:")

                for i, q in enumerate(quiz_data["questions"], 1):
                    user_answer = st.session_state.quiz_answers.get(i, "")
                    correct = q["correct"]
                    is_correct = user_answer.startswith(correct)
                    if is_correct:
                        score += 1

                    with st.expander(
                        f"Question {i}: {'✅ Correct' if is_correct else '❌ Incorrect'}"
                    ):
                        st.markdown(f"**{q['question']}**")
                        st.markdown(f"**Your answer:** {user_answer}")
                        st.markdown(f"**Correct answer:** {correct}")
                        if is_correct:
                            st.success("✅ Correct!")
                        else:
                            st.error("❌ Incorrect")

                percentage = (score / total) * 100
                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Your Score", f"{score}/{total}")
                with col2:
                    st.metric("Percentage", f"{percentage:.1f}%")
                with col3:
                    grade = (
                        "🏆 Excellent!" if percentage >= 80
                        else ("👍 Good!" if percentage >= 60 else "📚 Keep studying!")
                    )
                    st.metric("Grade", grade)

                if st.button("🔄 Take Another Quiz", use_container_width=True):
                    st.session_state.quiz_data = None
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.rerun()

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center;color:#666;'>"
        "Made with ❤️ using Streamlit · AutoGen v0.2 GroupChat · 6 Collaborating Agents · OpenAI"
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()