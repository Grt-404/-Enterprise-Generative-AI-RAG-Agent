import httpx

models = httpx.get("https://openrouter.ai/api/v1/models").json()["data"]
for m in models:
    if "deepseek" in m["id"].lower():
        print(m["id"])