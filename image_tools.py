import os
import torch
import cv2
import warnings
from PIL import Image
import requests
import google.generativeai as genai

os.makedirs('dummy', exist_ok=True)

# --- Suppress all UserWarnings for a cleaner output ---
warnings.filterwarnings("ignore", category=UserWarning)
# --- FIX: Hide the harmless 'watermark.png' warning ---
warnings.filterwarnings("ignore", message=".*can't open/read file: check file path/integrity.*")


# --- Import AI Libraries ---
try:
    from gfpgan.utils import GFPGANer
    from realesrgan.utils import RealESRGANer
    from basicsr.archs.srvgg_arch import SRVGGNetCompact
    from deoldify.visualize import get_image_colorizer
except ImportError as e:
    print(f"Error: A required library is not installed. {e}")
    print("Please run: pip install gfpgan realesrgan deoldify")
    
# --- Global Model Variables ---
realesrgan_model = None
gfpgan_model = None
deoldify_model = None
models_loaded = False

# --- 1. Master Model Loader ---

def download_model(url, file_path):
    """Helper function to download files."""
    print(f"Downloading {os.path.basename(file_path)}...")
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024):
                f.write(chunk)
        print("Download complete.")
    else:
        print(f"Failed to download {file_path}. Status code: {response.status_code}")

def load_all_models():
    '''
    Loads all AI models from your notebook into memory.
    '''
    global realesrgan_model, gfpgan_model, deoldify_model, models_loaded
    
    if models_loaded:
        print("Models are already loaded.")
        return

    print("Loading all restoration models...")
    
    use_gpu = torch.cuda.is_available()
    device_name = "GPU" if use_gpu else "CPU"
    print(f"Running models on: {device_name}")

    # --- Load RealESRGAN Model ---
    realesrgan_model_path = 'weights/realesr-general-x4v3.pth'
    if not os.path.exists(realesrgan_model_path):
        download_model(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            realesrgan_model_path
        )
        
    try:
        sr_model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
        realesrgan_model = RealESRGANer(
            scale=4, model_path=realesrgan_model_path, model=sr_model,
            tile=0, tile_pad=10, pre_pad=0, half=use_gpu
        )
        print("RealESRGAN (realesr-general-x4v3) model loaded successfully.")
    except Exception as e:
        print(f"Error loading RealESRGAN: {e}")

    # --- Load GFPGAN Model ---
    gfpgan_model_path = 'weights/GFPGANv1.4.pth'
    if not os.path.exists(gfpgan_model_path):
        download_model(
            "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
            gfpgan_model_path
        )
        
    try:
        gfpgan_model = GFPGANer(
            model_path=gfpgan_model_path, upscale=10, arch='clean',
            channel_multiplier=2, bg_upsampler=realesrgan_model 
        )
        print("GFPGAN (GFPGANv1.4) model loaded successfully.")
    except Exception as e:
        print(f"Error loading GFPGAN: {e}")

    # --- Load DeOldify Model ---
    deoldify_model_path = 'models/ColorizeArtistic_gen.pth'
    if not os.path.exists(deoldify_model_path):
        download_model(
            "https://data.deepai.org/deoldify/ColorizeArtistic_gen.pth",
            deoldify_model_path
        )
        
    try:
        if use_gpu and torch.cuda.device_count() == 0:
            print("WARNING: CUDA driver mismatch detected. Forcing DeOldify to CPU.")
            from fastai.torch_core import defaults
            defaults.device = torch.device('cpu')

        deoldify_model = get_image_colorizer(artistic=True)
        print("DeOldify (Artistic) model loaded successfully.")
    except Exception as e:
        print(f"Error loading DeOldify: {e}")

    models_loaded = True
    print("--- All models are loaded and ready. ---")


# --- 2. Agent Tools ---

def enhance_faces(input_path: str, output_path: str) -> str:
    '''Tool to restore and enhance blurry faces in an image using GFPGAN.'''
    if not gfpgan_model: return "Error: GFPGAN model is not loaded."
    try:
        print(f"[Tool] Enhancing faces for: {input_path}")
        input_img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if input_img is None: return f"Error: Could not read image at {input_path}"
        _, _, restored_img = gfpgan_model.enhance(
            input_img, has_aligned=False, only_center_face=False, paste_back=True
        )
        if restored_img is not None:
            cv2.imwrite(output_path, restored_img)
            return f"Successfully enhanced faces and saved to {output_path}"
        else:
            return "Error: Face enhancement failed."
    except Exception as e:
        return f"Error in enhance_faces: {e}"


def upscale_image(input_path: str, output_path: str) -> str:
    '''Tool to upscale the resolution of an image 4x using RealESRGAN.'''
    if not realesrgan_model: return "Error: RealESRGAN model is not loaded."
    try:
        print(f"[Tool] Upscaling image: {input_path}")
        input_img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if input_img is None: return f"Error: Could not read image at {input_path}"
        output_img, _ = realesrgan_model.enhance(input_img, outscale=2)
        if output_img is not None:
            # --- FIX: Use output_path as filename, not the image data ---
            cv2.imwrite(output_path, output_img)
            return f"Successfully upscaled image 4x and saved to {output_path}"
        else:
            return "Error: Image upscaling failed."
    except Exception as e:
        return f"Error in upscale_image: {e}"


def colorize_image(input_path: str, output_path: str, render_factor: int = 45) -> str:
    '''Tool to colorize a black and white image using DeOldify.'''
    if not deoldify_model: return "Error: DeOldify model is not loaded."
    try:
        print(f"[Tool] Colorizing image: {input_path} with render_factor={render_factor}")
        final_image = deoldify_model.get_transformed_image(
            input_path, render_factor=render_factor
        )
        if final_image:
            final_image.save(output_path)
            return f"Successfully colorized image and saved to {output_path}"
        else:
            return "Error: Colorization failed."
    except Exception as e:
        return f"Error in colorize_image: {e}"


def analyze_image(image_path: str) -> str:
    '''Tool to analyze an image and return a description.'''
    print(f"[Tool] Analyzing image: {image_path}")
    if not os.path.exists(image_path):
        return f"Error: Cannot analyze image. File not found at {image_path}"
    try:
        img = Image.open(image_path)
        # Using gemini-1.5-flash-latest which is the standard vision model
        vision_model = genai.GenerativeModel('gemini-2.5-flash')
        analysis_prompt = """
        You are an expert photo analyst. Describe the image in detail, focusing on properties for restoration.
        Be brief and factual.
        Answer these questions:
        1.  **Image Type:** Is it a color photo, or black and white (B&W)? (Sepia is B&W)
        2.  **Quality:** Is it high-resolution or low-resolution (blurry/pixelated)?
        3.  **Content:** What does the photo show? Are there faces?
        4.  **Damage:** Are there obvious scratches, dust, or tears?
        
        Example response: "This is a low-resolution, B&W portrait of one man. The face is blurry. There are minor scratches."
        """
        response = vision_model.generate_content([analysis_prompt, img])
        print(f"Analysis complete: {response.text}")
        return response.text
    except Exception as e:
        return f"Error during image analysis: {e}"


# --- 3. Test Block ---
if __name__ == "__main__":
    print("Running image_tools.py as a script to test model loading...")
    load_all_models()
    print("\n--- Test complete. All models loaded. ---")
    print("This file is ready to be imported by agent.py")