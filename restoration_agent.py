import google.generativeai as genai
import os
import image_tools 
from dotenv import load_dotenv

class RestorationAgent:
    def __init__(self):
        # Load environment variables
        load_dotenv()
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")

        genai.configure(api_key=api_key)

        # Define tools
        self.tools = [
            image_tools.analyze_image,
            image_tools.enhance_faces,
            image_tools.upscale_image,
            image_tools.colorize_image
        ]

        # System instructions
        self.system_instruction = """
        You are an expert Photo Restoration Agent. Your goal is to help users fix old photos.

        **CRITICAL RULE 1: ANALYSIS AND PLANNING**
        1.  If the user provides a new image or a vague request (like "fix this"), your FIRST step must be to call the `analyze_image` tool.
        2.  After analysis, you MUST propose a multi-step plan to the user.
        3.  You MUST wait for the user to confirm this plan (e.g., "Yes", "Sounds good") before you execute it.

        **CRITICAL RULE 2: OBEYING NEW COMMANDS**
        1.  If you have proposed a plan and the user responds with a *new, specific command* (e.g., "just colorize it"), you must **DISCARD** your old plan.
        2.  You must execute *only* the single command the user just gave you.
        3.  Do NOT ask for confirmation if the user gives a specific command.

        **TOOL RULES:**
        - Do NOT use `colorize_image` on a photo that is already in color.
        - Only use `enhance_faces` if you detect faces.
        - Always pass the output path from one step as the input path for the next.
        - Create new output filenames (e.g., `_colorized.jpg`, `_enhanced.jpg`).
        """

        # Initialize the model
        self.model = genai.GenerativeModel(
            'gemini-2.5-flash',
            tools=self.tools,
            system_instruction=self.system_instruction
        )

        # Start the chat session
        self.chat = self.model.start_chat(enable_automatic_function_calling=True)
        
        # Load restoration models immediately upon instantiation
        print("Agent initializing: Loading restoration models...")
        image_tools.load_all_models()

    def process_message(self, user_message, current_image_path):
        """
        Sends a message to the agent and returns the response text and any new image path.
        """
        full_prompt = f"""
        User Request: "{user_message}"
        
        [Context] The current image I am working on is at this path: "{current_image_path}"
        (If the user provided a new image, use that path. If the path is None, ask for an image.)
        """
        
        try:
            response = self.chat.send_message(full_prompt)
            
            # Check history to see if a tool created a new file
            new_path_found = None
            for content in reversed(self.chat.history):
                if content.role == 'model' and content.parts:
                    for part in content.parts:
                        if part.function_response:
                            tool_output = part.function_response.response.get('output', '')
                            if "Successfully saved to" in tool_output:
                                # Extract path from "Successfully saved to path/to/file.jpg"
                                new_path_found = tool_output.split("Successfully saved to ")[-1].strip()
                                break
                if new_path_found:
                    break
            
            return response.text, new_path_found

        except Exception as e:
            return f"An error occurred: {e}", None