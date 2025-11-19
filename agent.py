import google.generativeai as genai
import os
import image_tools
import json

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from dotenv import load_dotenv
load_dotenv()

GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable not set.")
genai.configure(api_key=GOOGLE_API_KEY)

model = genai.GenerativeModel('gemini-2.5-flash') # Use this for speed

# These are the Python functions the agent can call
tools = [
    image_tools.enhance_faces,
    image_tools.upscale_image,
    image_tools.colorize_image,
]

agent = model.start_chat(enable_automatic_function_calling=True)
def run_agent(prompt, initial_image_path):
    print(f"--- New Job ---")
    print(f"Goal: {prompt}")
    print(f"Image: {initial_image_path}")
    print("-" * 20)

    # Load all models once at the start
    try:
        image_tools.load_all_models()
    except Exception as e:
        print(f"Fatal error loading models: {e}")
        return

    # Keep track of the file path as it gets modified
    current_image_path = initial_image_path
    
    print("Agent is thinking...")
    response = agent.send_message(f"User request: '{prompt}'. Initial image is at: '{initial_image_path}'")
    
    print("\n--- Agent's Execution Log ---")
    for content in agent.history:
        if content.role == 'model' and content.parts:
            for part in content.parts:
                if part.function_call:
                    print(f"Tool Call: {part.function_call.name}")
                    print(f"Arguments: {dict(part.function_call.args)}")
                if part.function_response:
                    print(f"Tool Result: {part.function_response.response['output']}")
    print("-" * 20)

    # Print the agent's final, summarized response
    print("\n--- Agent's Final Report ---")
    print(response.parts[0].text)

# --- 4. Run the Agent! ---

if __name__ == "__main__":
    input_file = "test_photos/test_photos/e.jpg"
    user_prompt = "This is a low-res, black and white photo of my grandfather. Please fix it."

    run_agent(user_prompt, input_file)