"""
module to run navigation api 

available models:
models = [
    'claude-3-haiku', 'claude-3-opus', 'claude-3.5-haiku', 'claude-3.5-sonnet', 
    'claude-3.5-sonnet-v2', 'claude-3.7-sonnet', 'claude-4-sonnet', 
    'claude-4.5-sonnet', 'codestral-22b', 'command-r', 'command-r-plus', 
    'gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-2.5-flash', 
    'gemini-2.5-pro', 'gemma-3-27b-it', 'gpt-4.1', 'gpt-4.1-mini', 'gpt-4.1-nano', 
    'gpt-4o', 'gpt-4o-mini', 'gpt-5', 'gpt-5-mini', 'gpt-5-nano', 'gpt-oss-20b', 
    'gpt-oss-120b', 'gpt-image-1', 'granite-3.3-8b-instruct', 'llama-3.3-70b-instruct', 
    'llama-3.1-70b-instruct', 'llama-3.1-8b-instruct', 'llama-3.1-nemotron-nano-8B', 
    'mistral-7b-instruct', 'mistral-large', 'mistral-large-2', 'mistral-small', 
    'mistral-small-3.1', 'magistral-small', 'nova-micro', 'nova-lite', 'nova-pro', 
    'o1', 'o1-preview', 'o3', 'o3-mini', 'o4-mini', 'o4-mini-medium', 
    'o4-mini-high', 'nomic-embed-text-v1.5', 'sfr-embedding-mistral', 
    'text-embedding-3-large', 'text-embedding-3-small'
]
"""

import os

import openai
from dotenv import load_dotenv

load_dotenv()


if __name__ == "__main__":
    client = openai.OpenAI(
        api_key=os.environ["NAVIGATOR_API_KEY"],  # set in .env (see .env.example)
        base_url="https://api.ai.it.ufl.edu" # LiteLLM Proxy is OpenAI compatible, Read More: https://docs.litellm.ai/docs/proxy/user_keys
    )

    response = client.chat.completions.create(
        model="gpt-oss-120b", # model to send to the proxy
        messages = [
            {
                "role": "user",
                "content": "this is a test request, write a sentence"
            }
        ]
    )
    msg = response.choices[0].message.content
    print(msg)
