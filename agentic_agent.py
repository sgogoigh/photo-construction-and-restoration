import google.generativeai as genai
import os
import image_tools
import json
from PIL import Image

from dotenv import load_dotenv
load_dotenv()
# --- 1. Setup (Done ONCE) ---
try:
    genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))
    
    all_tools = [
        image_tools.analyze_image, # <-- The new "vision" tool
        image_tools.enhance_faces,
        image_tools.upscale_image,
        image_tools.colorize_image
    ]
    
    model = genai.GenerativeModel(
        'gemini-2.5-flash',
        tools=all_tools,  # <-- 'tools' argument
        # --- THIS IS THE NEW, STRICTER INSTRUCTION ---
        system_instruction="""
            You are an expert Photo Restoration Agent.
            Your goal is to help users fix old photos.
    
            **YOUR BEHAVIOR:**
            1.  **Analyze First:** If the user's request is vague (e.g., "fix this," "make it better"), your FIRST step must be to call the `analyze_image` tool.
            2.  **Specific Commands:** If the user gives a specific command (e.g., "colorize this image," "upscale this"), you must **ONLY** execute that command. Do not add extra steps from a previous plan.
            3.  **Propose Plans:** After an analysis, you must create a multi-step plan and **propose it to the user.**
            4.  **Wait for Confirmation:** Do NOT execute a multi-step plan until the user confirms (e.g., "yes," "proceed," "looks good"). A new command from the user (like "just colorize it") means they REJECTED your plan.
    
            **TOOL RULES:**
            - Do NOT use `colorize_image` on a photo that is already in color (sepia is not color).
            - Only use `enhance_faces` if you detect faces in the analysis.
            - Only use `upscale_image` if the analysis says it's low-resolution.
            
            After execution, tell them what you did and where the file is.
            """
    )

    # We create ONE agent. All arguments have been moved above.
    agent_chat = model.start_chat(
        enable_automatic_function_calling=True,
    )
    
    print("Loading all AI models into memory...")
    image_tools.load_all_models()
    print("--- All models loaded. Agent is ready. ---")

except Exception as e:
    print(f"Error during setup: {e}")
    exit()

# This variable will track the most recent image
current_image_path = None

# --- 2. The Main Agentic Loop ---
def run_conversation():
    global current_image_path
    
    print("\nStarting new conversation. Type 'exit' to quit.")
    
    while True:
        prompt = input("\nYou: ")
        if prompt.lower() in ['exit', 'quit']:
            print("Agent: Goodbye!")
            break

        # --- This is the key ---
        # We send the new prompt *and* the path to the last image
        # This gives the agent "memory"
        full_prompt = f"""
        User Request: "{prompt}"
        
        [Context] The current image I am working on is at this path: "{current_image_path}"
        (If the user provides a new path, use that instead. If the path is None or empty, you MUST ask the user to provide an image path before doing anything else.)
        """
        
        try:
            print("Agent is thinking...")
            response = agent_chat.send_message(full_prompt)
            
            new_path_found = None
            for content in reversed(agent_chat.history):
                if content.role == 'model' and content.parts:
                    for part in content.parts:
                        if part.function_response:
                            # A tool was called. Let's see what it returned.
                            tool_output = part.function_response.response.get('output', '')
                            if "Successfully saved to" in tool_output:
                                # Example: "Successfully saved to working/enhanced_faces.jpg"
                                new_path_found = tool_output.split("Successfully saved to ")[-1].strip()
                                break
                if new_path_found:
                    break
            
            if new_path_found:
                current_image_path = new_path_found
                print(f"[Agent updated current image to: {current_image_path}]")
            
            print(f"\nAgent: {response.parts[0].text}")
            
        except Exception as e:
            print(f"An error occurred: {e}")

# --- 3. Run the Agent! ---
if __name__ == "__main__":
    # We ask for the first image path here
    while True:
        path = input("Enter the path to your first image: ")
        if os.path.exists(path):
            current_image_path = path
            break
        else:
            print("File not found. Please try again.")
            
    run_conversation()