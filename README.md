# 🤖 Humanoid AI Prototype

A simulation-based AI assistant that combines Large Language Models, Machine Learning, computer vision, voice interaction and system monitoring into one interactive dashboard.

The project demonstrates how different AI components can work together to create an intelligent humanoid assistant capable of understanding user requests, processing different inputs and generating contextual responses.

> **Note:** This is a software-based prototype. It does not involve physical humanoid hardware or real-world robot movement. Sensor functionalities are simulated or obtained from the host computer.

## ✨ Features

### 💬 AI Conversations
- Interactive text-based conversations.
- Context-aware response generation using NVIDIA Nemotron.
- Conversation history and memory support.
- Retrieval of relevant information using LangChain and BM25.

### 🧠 Intent Classification
- Identifies the purpose behind user messages.
- Uses Scikit-learn for intent classification.
- Provides classification labels and confidence scores.

### 😊 Sentiment Analysis
- Analyses the emotional tone of user messages.
- Uses a Hugging Face sentiment analysis model.
- Classifies messages as Positive, Negative or Neutral.

### 👁️ Vision Analysis
- Webcam-based image capture.
- Image upload and analysis.
- Integrates visual input into the assistant's functionality.

### 🎙️ Voice Interaction
- Speech-to-Text (STT) for converting spoken input into text.
- Text-to-Speech (TTS) for generating spoken responses.
- Uses NVIDIA Speech APIs.

### 📊 System Monitoring
- CPU usage monitoring.
- RAM usage and availability.
- Battery percentage and charging status.
- CPU temperature monitoring when available.

### 💡 Task Recommendations
- Provides suggestions based on user requests and available system information.
- Includes sensor-condition classification into Normal, Warning and Critical categories.

### 🗂️ Conversation Memory
- Stores conversation history using MySQL.
- Maintains session information.
- Stores relevant user information for future interactions.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Frontend dashboard |
| FastAPI | Backend API development |
| NVIDIA Nemotron | LLM-based response generation |
| Hugging Face Transformers | Sentiment analysis |
| Scikit-learn | Intent classification |
| LangChain | Knowledge retrieval workflow |
| BM25 | Relevant document retrieval |
| PyTorch | Sensor condition classification |
| MySQL | Conversation storage and memory |
| NVIDIA Speech APIs | Speech-to-Text and Text-to-Speech |
| Docker | Application containerisation |
| Git & GitHub | Version control |

## 🏗️ System Architecture

The application is organised into three main components:

1. **Frontend – Streamlit**
   - Provides the interactive dashboard.
   - Handles text, voice and webcam interactions.
   - Displays AI responses, sensor information and recommendations.

2. **Backend – FastAPI**
   - Processes incoming requests.
   - Connects the frontend with AI and ML components.
   - Handles intent classification, response generation, vision requests and conversation management.

3. **Database – MySQL**
   - Stores conversation history.
   - Maintains user memory.
   - Supports context retrieval across interactions.

### Application Workflow

```text
                User Input
                    |
                    v
             Streamlit Frontend
                    |
                    v
              FastAPI Backend
                    |
          +---------+----------+
          |         |          |
          v         v          v
       Intent   Sentiment   Knowledge
   Classification Analysis  Retrieval
          |         |          |
          +---------+----------+
                    |
                    v
             NVIDIA Nemotron
                    |
                    v
             Generated Response
                    |
                    v
             Streamlit Frontend
                    |
                    v
               User Output
```

Voice and vision functionalities use their respective processing flows alongside the main interaction system.

## 🔄 Voice Processing Workflow

```text
User Speech
     |
     v
Speech-to-Text
     |
     v
Text Input
     |
     v
AI Processing
     |
     v
Generated Response
     |
     v
Text-to-Speech
     |
     v
Audio Output
```

The frontend communicates directly with NVIDIA Speech APIs for speech recognition and speech generation.

## 🗄️ Database Structure

**Database:** `humanoid_memory`

The project uses two main MySQL tables:

| Table | Purpose |
|---|---|
| `chat_history` | Stores user messages, AI responses, roles, sessions and timestamps |
| `user_memory` | Stores relevant information for future interactions |

## 🐳 Docker Integration

The application is containerised using Docker and organised into three services:

- **Frontend:** Streamlit dashboard.
- **Backend:** FastAPI application.
- **Database:** MySQL server.

Docker Compose is used to manage the services and their communication.

## 🚀 Future Improvements

- Integration with physical humanoid hardware.
- Real-time hardware sensor integration.
- Improved vision and speech capabilities.
- More advanced decision-making mechanisms.
- Enhanced context-aware conversations.
- Expanded AI analytics and performance monitoring.

## 🎯 Learning Outcomes

Working on this project provided practical experience with:

- Integrating multiple AI and ML components.
- Working with LLM APIs and Hugging Face models.
- Building frontend and backend applications.
- Developing and connecting REST APIs.
- Managing relational databases using MySQL.
- Implementing voice and vision-based interactions.
- Containerising applications using Docker.

---

**Project:** Humanoid AI Prototype  
**Category:** Artificial Intelligence | Machine Learning | Software Development  
**Status:** Simulation-based prototype under development.
