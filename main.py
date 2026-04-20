"""
AI Engineering Journey - Week 3
A CLI chatbot using the OpenAI API with conversation history.
"""

from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, APIConnectionError, RateLimitError

# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────

# load_dotenv() reads your .env file and puts OPENAI_API_KEY
# into the environment — like a safe locker for secrets.
load_dotenv()

# The OpenAI client automatically reads OPENAI_API_KEY from
# the environment. You never write the key in code.
openai = OpenAI()


# ─────────────────────────────────────────────
# UNDERSTANDING THE FIELDS (read this carefully)
# ─────────────────────────────────────────────
#
# client.chat.completions.create(
#
#   model="gpt-4o-mini"
#     The AI model to use. Think of this like choosing which brain to hire.
#     - "gpt-4o-mini"  → fast, cheap, great for most tasks  ← start here
#     - "gpt-4o"       → smarter, slower, more expensive
#     - "gpt-3.5-turbo"→ older, very cheap, less capable
#
#   messages=[...]
#     This is the conversation history — a list of message dicts.
#     Every message has two keys: "role" and "content".
#
#     ROLES:
#     - "system"    → Instructions for the AI. Sets its personality/rules.
#                     The AI follows this silently — the user never sees it.
#                     Example: "You are a helpful coding tutor."
#
#     - "user"      → What the human typed. This is YOUR message.
#                     Example: "What is a for loop?"
#
#     - "assistant" → What the AI replied previously.
#                     You include past AI replies so it remembers the conversation.
#                     Example: "A for loop repeats code a set number of times."
#
#     The messages list is the entire conversation memory.
#     OpenAI has NO memory between calls — you must send the full history every time.
#
#   temperature=0.7
#     Controls randomness/creativity. Range: 0.0 to 2.0
#     - 0.0 → deterministic, always the same answer (good for code/math)
#     - 0.7 → balanced, natural conversation  ← good default
#     - 1.5 → very creative / unpredictable (good for brainstorming)
#
#   max_tokens=500
#     Maximum length of the AI's reply (1 token ≈ 0.75 words).
#     500 tokens ≈ ~375 words. Prevents runaway long responses & controls cost.
#     The AI may stop earlier if its answer is naturally shorter.
# )
# ─────────────────────────────────────────────


def chat(messages: list) -> str:
    """
    Send the full conversation history to OpenAI and get the AI's reply.
    Returns just the text of the reply as a string.
    """
    try:
        response = openai.chat.completions.create(
            model="gpt-4.1-mini",   # fast and cheap — perfect for learning
            messages=messages,     # the full conversation history list
            temperature=0.7,       # balanced creativity
            max_tokens=500,        # keep replies reasonably sized
        )
        # response.choices[0].message.content is the AI's reply text
        return response.choices[0].message.content or ""

    except AuthenticationError:
        return "ERROR: Invalid API key. Check your .env file — make sure OPENAI_API_KEY is set correctly."
    except RateLimitError:
        return "ERROR: Rate limit hit. You've exceeded your quota or are sending too many requests."
    except APIConnectionError:
        return "ERROR: Could not connect to OpenAI. Check your internet connection."


def run_chatbot():
    """
    The main CLI chatbot loop.
    Keeps the full conversation history in a list so the AI remembers context.
    """
    print("=" * 50)
    print("  AI Chatbot — powered by OpenAI")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 50)
    print()

    # The conversation starts with a system message.
    # This is your instructions to the AI — it shapes all its responses.
    # The user never sees this, but the AI always follows it.
    conversation_history = [
        {
            "role": "system",
            "content": (
                "You are a friendly and patient AI assistant helping a beginner "
                "learn about AI engineering. Keep your answers clear and concise. "
                "When explaining technical concepts, use simple analogies."
            ),
        }
    ]

    while True:
        # Get input from the user
        user_input = input("You: ").strip()

        # Allow the user to exit
        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Great first session.")
            break

        # Don't send empty messages
        if not user_input:
            continue

        # Add the user's message to conversation history.
        # This is how the AI knows what you just said.
        conversation_history.append({
            "role": "user",
            "content": user_input,
        })

        # Call the API with the FULL history — not just the latest message.
        # OpenAI has no memory; you reconstruct the conversation every call.
        print("\nAI: ", end="", flush=True)
        ai_reply = chat(conversation_history)
        print(ai_reply)
        print()

        # Add the AI's reply to history too.
        # This is how the AI "remembers" what IT said in future turns.
        conversation_history.append({
            "role": "assistant",
            "content": ai_reply,
        })


# ─────────────────────────────────────────────
# Entry point — only runs when you execute this file directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run_chatbot()
