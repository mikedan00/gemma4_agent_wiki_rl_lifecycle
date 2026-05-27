# Gemma4 Agent Wiki AGI Final

최종 통합 버전입니다.

## 포함 기능

1. HF_TOKEN 기반 `google/gemma-4-26B-A4B-it` 호출
2. VS Code 로컬 실행
3. Streamlit UI
4. Agent Life Wiki
5. Shared Self-Wiki
6. Skill Pattern 추출/강화
7. RL Policy Q-learning
8. Case Matching Layer
   - exact: 동일 사례는 기존 행동 패턴 그대로 실행
   - similar: 유사 사례는 일부 step만 재사용 후 재조합
   - new: 신규 사례는 최초 Pattern으로 학습
9. Reward Events 저장
10. LoRA/QLoRA 학습용 JSONL export

## 실행

```powershell
cd gemma4_agent_wiki_rl_lifecycle
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

`.env`에 `HF_TOKEN=hf_본인토큰`을 넣으세요.
