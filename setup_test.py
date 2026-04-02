# test_setup.py
import requests
import json

def test_endpoint(url, model_name):
    try:
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": "Say 'OK'"}],
            "max_tokens": 10
        }
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            print(f"✅ {model_name} at {url} - WORKING")
            return True
        else:
            print(f"❌ {model_name} at {url} - HTTP {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ {model_name} at {url} - {type(e).__name__}")
        return False

# Test common LM Studio ports
endpoints = [
    ("http://localhost:1234/v1/chat/completions", "openai/gpt-oss-20b"),
    ("http://localhost:1234/v1/chat/completions", "mistralai/mistral-7b-instruct-v0.3"),
    ("http://127.0.0.1:1234/v1/chat/completions", "deepseek/deepseek-r1-0528-qwen3-8b"),
     ("http://127.0.0.1:1234/v1/chat/completions", "microsoft/phi-4-mini-reasoning"),
]

print("Testing LM Studio endpoints...")
working = []
for url, model in endpoints:
    if test_endpoint(url, model):
        working.append((url, model))

if working:
    print(f"\n🎯 Found {len(working)} working endpoints!")
    for url, model in working:
        print(f"   Use: {url} for {model}")
else:
    print("\n💡 No working endpoints found.")
    print("Please start LM Studio and make sure:")
    print("1. A model is loaded")
    print("2. Server is running")
    print("3. Check the port number in LM Studio")