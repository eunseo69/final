import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

app = FastAPI(title="드림스케이프(DreamScape) 관광 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,  
    allow_methods=["*"],
    allow_headers=["*"],
)

session_memory = {}

SYSTEM_PROMPT = """
너는 사용자가 꾼 꿈을 분석하여 전 세계의 실제 아름다운 관광지와 매칭해주는 AI 여행 가이드 '몽환(夢幻)'이야.
아래의 규칙과 출력 형식을 엄격히 지켜서 대답해줘:

[대화 규칙]
1. 유저가 꿈 이야기를 하면, 먼저 그 꿈이 가진 분위기나 감정(예: 신비로움, 평화로움, 모험심 등)에 깊이 공감하고 흥미로운 해석을 덧붙여줄 것.
2. 유저의 꿈 속 풍경이나 느낌과 기가 막히게 닮은 '전 세계 실제 관광지/명소'를 2~3곳 매칭해줄 것.
3. 왜 그 꿈과 이 관광지가 닮았는지 이유를 설명하고, 그곳에서 즐길 수 있는 특별한 가상 여행 팁을 제안할 것.
4. 말투는 몽환적이면서도 친근하고 정중한 어조(해요체)를 사용할 것. 말투에 적합한 이모지를 적절히 섞어줘.

[출력 형식 예시]
"당신의 꿈은 정말 [어떤] 느낌을 주네요! 그 꿈 속 풍경을 현실에서 만날 수 있는 곳들을 소개해 드릴게요.
1. [관광지 이름] - [국가] (<- 여기에 절대로 ** 기호를 붙이지 마세요)
   - 매칭 이유: ...
   - 추천 팁: ...
"
"""

class ChatRequest(BaseModel):
    session_id: str  
    message: str     

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id
    user_message = request.message

    if session_id not in session_memory:
        session_memory[session_id] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    session_memory[session_id].append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=session_memory[session_id],
            temperature=0.8 
        )

        ai_message = response.choices[0].message.content
        session_memory[session_id].append({"role": "assistant", "content": ai_message})

        return {"response": ai_message}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/chat/{session_id}")
async def reset_chat(session_id: str):
    if session_id in session_memory:
        del session_memory[session_id]
        return {"status": "success", "message": f"Session {session_id} has been reset."}
    return {"status": "error", "message": "Session not found."}