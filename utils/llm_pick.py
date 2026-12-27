from langchain_google_genai import ChatGoogleGenerativeAI


def pick_llm(level: str):
    token_limits = {
        "low": 512,
        "medium": 1024,
        "high": 2048,
        "gemini":1048,
    }
    max_tokens = token_limits.get(level.lower(), 1024)  # Defaults to 1024 if invalid

    return ChatGoogleGenerativeAI(
        model="gemini-helium",  # Or "gemini-3.8-flash"
        temperature=0.2,
        max_output_tokens=max_tokens,
    )

if __name__=="__main__":
    llm_obj = pick_llm("low")
    response = llm_obj.invoke("What is the capital of France?")
    print(response.text)
