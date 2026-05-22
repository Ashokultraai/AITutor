# 🎓 AI Tutor — AutoGen Multi-Agent System

> A Streamlit-powered tutoring application built on **AutoGen v0.2 GroupChat**, where 6 collaborating AI agents explain concepts, summarize text, generate flashcards, and create interactive quizzes — in 14 languages.

---

## ✨ Features

| Tab | What it does |
|-----|-------------|
| 📚 **Explain Concept** | Explains any topic across 5 complexity levels (Age 5 → Expert) |
| 📝 **Summarize Text** | Compresses long text to a target percentage of its original length |
| 🎴 **Flashcards** | Generates structured Q&A study cards as validated JSON |
| ❓ **Quiz Me** | Creates multiple-choice quizzes with instant scoring and feedback |

All outputs pass through a **CriticAgent** review step before being shown to the user.

---

## 🤖 Multi-Agent Architecture

This project uses AutoGen's `GroupChat` so all 6 agents share a single conversation thread per request — real multi-agent collaboration, not isolated one-shot chats.

```
UserProxy
  └─► OrchestratorAgent  (router & coordinator)
            ├─► ExplainerAgent    (concept explanation)
            ├─► SummarizerAgent   (text compression)
            ├─► FlashcardAgent    (JSON flashcard generation)
            ├─► QuizAgent         (JSON quiz generation)
            └─► CriticAgent       (quality & accuracy reviewer)
```

**Request flow for every tab:**

```
1. UserProxy seeds the GroupChat with a structured task message
2. OrchestratorAgent reads the task → emits a delegation token
3. Token-based speaker_selection_method routes to the right specialist
4. Specialist produces output (plain text or JSON)
5. OrchestratorAgent calls CriticAgent to review / improve the output
6. OrchestratorAgent returns the final answer and emits TERMINATE
```

### Key AutoGen features used

- **`GroupChat`** — all agents share one message thread, enabling context-aware collaboration
- **`GroupChatManager`** — manages turn-taking and termination
- **Custom `speaker_selection_method`** — deterministic token-based routing (no extra LLM call for routing decisions)
- **`OrchestratorAgent`** — drives the workflow via delegation tokens (`>>DELEGATE:EXPLAINER<<`, etc.)
- **`CriticAgent`** — validates every specialist reply for accuracy, completeness, and correct JSON structure
- **Differentiated `llm_config`** — `temperature=0.3` for precise agents (Orchestrator, Critic, Summarizer); `temperature=0.9` for creative agents (Flashcard)

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | [Streamlit](https://streamlit.io/) |
| Multi-agent framework | [AutoGen v0.2](https://github.com/microsoft/autogen) (`pyautogen`) |
| LLM | OpenAI `gpt-4o-mini` |
| Language support | 14 languages via agent `system_message` |
| Config | `python-dotenv` |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ai-tutor-autogen.git
cd ai-tutor-autogen
```

### 2. Install dependencies

```bash
pip install pyautogen streamlit python-dotenv openai
```

Or with a requirements file:

```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...your-key-here...
```

Or export it in your shell:

```bash
export OPENAI_API_KEY=sk-...your-key-here...
```

### 4. Run the app

```bash
streamlit run AItutor_autogen.py
```

The app will open at `http://localhost:8501`.

---

## 📁 Project Structure

```
ai-tutor-autogen/
├── AItutor_autogen.py   # Main application (agents + Streamlit UI)
├── .env                 # Your API key (never commit this)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📦 requirements.txt

```
pyautogen>=0.2.0
streamlit>=1.35.0
python-dotenv>=1.0.0
openai>=1.0.0
```

---

## 🌍 Supported Languages

English · Spanish · French · German · Chinese · Hindi · Tamil · Japanese · Korean · Arabic · Portuguese · Russian · Italian · Dutch

---

## ⚙️ Configuration

All LLM settings are at the top of `AItutor_autogen.py`:

```python
LLM_CONFIG         # temperature=0.7  — default (ExplainerAgent, QuizAgent)
LLM_CONFIG_PRECISE # temperature=0.3  — OrchestratorAgent, CriticAgent, SummarizerAgent
LLM_CONFIG_CREATIVE# temperature=0.9  — FlashcardAgent
```

To swap models, change `"model": "gpt-4o-mini"` to any OpenAI model (e.g., `"gpt-4o"`).

---

## 🔒 Security Notes

- Never commit your `.env` file or API key to version control.
- Add `.env` to your `.gitignore` (see below).

```gitignore
# .gitignore
.env
__pycache__/
*.pyc
.streamlit/
```

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request


---

## 🙏 Acknowledgements

- [Microsoft AutoGen](https://github.com/microsoft/autogen) — multi-agent conversation framework
- [Streamlit](https://streamlit.io/) — rapid UI for Python apps
- [OpenAI](https://openai.com/) — language model provider
