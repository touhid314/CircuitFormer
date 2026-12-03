"""
requirements:
pip install google-genai, openai, moviepy==1.0.3
"""

import os
import re
import json
import base64
import time
import shutil
from typing import Optional, List, Dict, Any

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

import importlib.util as _importlib_util


def _load_local_logger():
    logger_path = os.path.join(os.path.dirname(__file__), "logger.py")
    spec = _importlib_util.spec_from_file_location("cktformer_logger", logger_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local logger.py from {logger_path}")
    module = _importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Logger


Logger = _load_local_logger()

# --- API CLIENTS & UTILITIES ---
try:
    from openai import OpenAI
except ImportError:
    print("OpenAI library not found. Please run 'pip install openai'")
    OpenAI = None

from google import genai
from google.genai import types

try:
    import cv2
    from PIL import Image
    import io
except ImportError:
    print("OpenCV or Pillow not found. Please run 'pip install opencv-python Pillow' for video support.")
    cv2 = None
    Image = None
    io = None

try:
    import moviepy.editor as mp
except ImportError:
    print("MoviePy library not found. Please run 'pip install moviepy' for audio extraction.")
    mp = None

class LLM_Model:
    """
    A wrapper for OpenAI (gpt-*) and Google Gemini (gemini-*) models,
    supporting system content, history, JSON output, and video+text input.
    On successful calls, `generate` returns either a string or parsed JSON;
    if an API call or processing step fails at runtime, it logs the error
    and returns None so callers can detect and handle failures explicitly.
    
    Requires environment variables:
    - OPENAI_API_KEY
    - GOOGLE_API_KEY
    """

    def __init__(self, 
                 model_name: str, 
                 system_content: Optional[str] = None,
                 return_json: bool = False):
        """
        Initializes the model client.

        Args:
            model_name (str): The name of the model (e.g., "gpt-4o", "gemini-2.5-flash").
            system_content (Optional[str]): The system prompt or instructions.
            return_json (bool): Default setting for returning parsed JSON.
        """
        self.logger = Logger() # <-- ADDED
        self.logger.info(f"Initializing LLM_Model with model: {model_name}")

        if not all([OpenAI, genai, cv2, Image, io]):
            self.logger.critical("One or more required libraries are not installed. Please check console messages.")
            raise ImportError("One or more required libraries are not installed. Please check messages above.")
            
        self.model_name = model_name
        self.system_content = system_content
        self.return_json = return_json
        
        self.history: List[Dict[str, str]] = [] 
        self._client: Any = None
        self.api_type: str = ""

        # Navigator API models
        navigator_models = [
            'gpt-oss-', 'llama-', 'mistral-', 'claude-', 'codestral-', 
            'command-r', 'granite-', 'nova-', 'nomic-', 'sfr-', 'gemma-'
        ]
        is_navigator = any(model_name.startswith(prefix) for prefix in navigator_models)

        if model_name.startswith("gpt-") or is_navigator:
            self.api_type = "openai"
            
            if is_navigator:
                api_key = os.environ.get("NAVIGATOR_API_KEY")
                if not api_key:
                    raise RuntimeError("NAVIGATOR_API_KEY is not set. Add it to .env (see .env.example).")
                base_url = "https://api.ai.it.ufl.edu"
                self.logger.info(f"Using Navigator API for model: {model_name}")
                self._client = OpenAI(api_key=api_key, base_url=base_url)
            else:
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    self.logger.error("OPENAI_API_KEY environment variable not set.")
                    raise ValueError("OPENAI_API_KEY environment variable not set.")
                self._client = OpenAI(api_key=api_key)
                
            self.logger.debug(f"OpenAI compatible client initialized (Target: {'Navigator' if is_navigator else 'OpenAI'}).")
            
        elif "gemini" in model_name:
            self.api_type = "google"
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                self.logger.error("GOOGLE_API_KEY environment variable not set.") # <-- ADDED
                raise ValueError("GOOGLE_API_KEY environment variable not set.")
            # Updated to new google-genai Client API (v1.49.0+)
            self._client = genai.Client(api_key=api_key)
            self.logger.debug("Google Gemini client initialized (Client API).") # <-- ADDED
        else:
            self.logger.error(f"Unsupported model_name: {model_name}.") # <-- ADDED
            raise ValueError(f"Unsupported model_name: {model_name}. Must start with 'gpt-' or contain 'gemini'.")

    import re

    def _clean_json(self, response_string: str) -> str:
        """
        Extracts the first valid JSON object or array from a string,
        handling optional markdown code fences (e.g., ```json ... ```).
        """
        if not response_string:
            return ""

        # 1. Try to find JSON within ```json ... ``` or ``` ... ``` fences.
        #    re.DOTALL makes '.' match newline characters.
        #    This regex looks for {..} or [..] *inside* the fences.
        fence_match = re.search(
            r'```(?:json)?\s*(\{.*\}|\[.*\])\s*```', 
            response_string, 
            re.DOTALL
        )
        
        if fence_match:
            # If found, return the captured group (the JSON part)
            return fence_match.group(1)

        # 2. If no fences found, fall back to the original logic:
        #    Find the first '{...}' or '[...]' block in the *entire* string.
        json_match = re.search(r'\{.*\}|\[.*\]', response_string, re.DOTALL)
        
        if json_match:
            # If found, return the matched block
            return json_match.group(0)
        
        # 3. If no JSON-like structure is found at all, return the original string
        return response_string
    
    def _preprocess_video_for_gemini(self, video_path: str) -> Optional[str]:
        """
        Optionally resample FPS and resize height for a video before uploading to Gemini,
        using MoviePy to preserve audio.

        Controlled by env vars:
          - GEMINI_VIDEO_FPS: float (e.g., '2.0')
          - GEMINI_VIDEO_RES: int height in pixels (e.g., '360')

        Returns path to a temporary preprocessed MP4 if any change requested and successful;
        otherwise returns None (caller should use original path).
        """
        fps_env = os.getenv("GEMINI_VIDEO_FPS")
        res_env = os.getenv("GEMINI_VIDEO_RES")
        if not fps_env and not res_env:
            return None

        try:
            target_fps = float(fps_env) if fps_env else None
        except ValueError:
            self.logger.warning(f"Invalid GEMINI_VIDEO_FPS='{fps_env}', ignoring FPS change.")
            target_fps = None

        try:
            target_h = int(res_env) if res_env else None
        except ValueError:
            self.logger.warning(f"Invalid GEMINI_VIDEO_RES='{res_env}', ignoring resize.")
            target_h = None

        if target_fps is None and target_h is None:
            return None

        if mp is None:
            self.logger.warning("MoviePy not available; cannot preprocess video with audio. Using original.")
            return None

        import tempfile as _tf
        tmp = _tf.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_path = tmp.name
        tmp.close()

        clip = None
        resized_clip = None
        try:
            clip = mp.VideoFileClip(video_path)
            orig_w, orig_h = clip.size
            new_h = target_h if target_h else orig_h
            if new_h <= 0:
                new_h = orig_h or 360
            if orig_h and orig_w:
                new_w = int(round(orig_w * (new_h / float(orig_h))))
            else:
                new_w = orig_w or new_h
            if new_w % 2 != 0:
                new_w += 1
            if new_h % 2 != 0:
                new_h += 1

            resized_clip = clip if (new_w == orig_w and new_h == orig_h) else clip.resize(newsize=(new_w, new_h))
            out_fps = target_fps if (target_fps and target_fps > 0) else getattr(clip, 'fps', None)

            # Try GPU encoder (NVENC) first, then fallback to CPU (libx264)
            tried_gpu = False
            try:
                tried_gpu = True
                resized_clip.write_videofile(
                    tmp_path,
                    fps=out_fps,
                    codec="h264_nvenc",
                    audio=True,
                    audio_codec="aac",
                    preset="fast",
                    threads=os.cpu_count() or 4,
                    verbose=False,
                    logger=None,
                )
            except Exception as e:
                self.logger.debug(f"GPU encode failed (h264_nvenc): {e}")
                resized_clip.write_videofile(
                    tmp_path,
                    fps=out_fps,
                    codec="libx264",
                    audio=True,
                    audio_codec="aac",
                    preset="medium",
                    threads=os.cpu_count() or 4,
                    verbose=False,
                    logger=None,
                )

            self.logger.info(
                f"Preprocessed video for Gemini: {video_path} -> {tmp_path} "
                f"(fps={out_fps if out_fps else 'orig'}, size={new_w}x{new_h}, audio=preserved, gpu={'yes' if tried_gpu else 'no'})"
            )

            # Optionally persist a copy under project_root/temp for inspection
            save_flag = (os.getenv("SAVE_TEMP") or "").strip().lower() == "true"
            if save_flag:
                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
                out_dir = os.path.join(project_root, "temp")
                os.makedirs(out_dir, exist_ok=True)
                base = os.path.splitext(os.path.basename(video_path))[0]
                dest_path = os.path.join(out_dir, f"{base}_preprocessed.mp4")
                try:
                    shutil.copy2(tmp_path, dest_path)
                    self.logger.info(f"Saved preprocessed video copy to: {dest_path}")
                except Exception as e:
                    self.logger.warning(f"Failed to save preprocessed copy to '{dest_path}': {e}")

            return tmp_path
        except Exception as e:
            self.logger.warning(f"MoviePy preprocessing failed; using original. Error: {e}")
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            return None
        finally:
            try:
                if resized_clip and resized_clip is not clip:
                    resized_clip.close()
            except Exception:
                pass
            try:
                if clip:
                    clip.close()
            except Exception:
                pass


    def _process_static_image(self, image_path: str) -> Dict:
        """
        Processes a single static image file into the Base64 format 
        required for OpenAI's 'image_url' content type.
        """
        self.logger.debug(f"Processing static image for OpenAI: {image_path}")
        if not os.path.exists(image_path):
            self.logger.error(f"Image file not found at: {image_path}")
            raise FileNotFoundError(f"Image file not found at: {image_path}")

        try:
            # Requires PIL (Image) and io to be imported
            img = Image.open(image_path)
            # Convert to RGB to ensure compatibility
            if img.mode not in ('RGB', 'L', 'P'): # Keep simple modes, convert others
                img = img.convert('RGB')
            
            # Save the image to a bytes buffer as JPEG for Base64 encoding
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG")
            
            # Encode the bytes to Base64
            base64_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            self.logger.info(f"Successfully converted static image: {image_path}")
            
            # Return the content dict structure for OpenAI
            return {
                "type": "image_url", 
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
            }
        except Exception as e:
            self.logger.error(f"Failed to process static image: {e}")
            raise

    def clear_history(self):
        """Clears the internal conversation history."""
        self.history = []
        self.logger.info("Conversation history cleared.") # <-- ADDED
        print("--- History Cleared ---") # <-- Kept this user-facing print

    def generate(self, 
                 prompt: str,
                 image_path: Optional[str] = None,
                 video_path: Optional[str] = None,
                 return_json: Optional[bool] = None,
                 keep_history: bool = False,
                 video_sample_fps: float = 1.0) -> Any: # <-- ADDED FPS PARAM
        """
        Generates a response from the model, with optional video input.

        Args:
            prompt (str): The user's text prompt.
            image_path (Optional[str]): Path to a static image file.
            video_path (Optional[str]): Path to a local video file.
            return_json (Optional[bool]): Overrides class default for returning JSON.
            keep_history (bool): Whether to use and update conversation history.
            video_sample_fps (float): Frames-per-second to sample for OpenAI.

        Returns:
            Any: The model's response (str or dict/list).
        """
        self.logger.info(f"Generate called with model: {self.model_name}")
        if image_path:
            self.logger.info(f"  ... with image: {image_path}")
        if video_path:
            self.logger.info(f"  ... with video: {video_path}")
            
        should_return_json = self.return_json if return_json is None else return_json
        self.logger.debug(f"  ... return_json={should_return_json}, keep_history={keep_history}")

        # Explicitly forbid video input for the OpenAI path in this wrapper.
        if video_path and self.api_type == "openai":
            self.logger.error(
                "OpenAI API wrapper does not support video input; use Google Gemini for video."
            )
            raise ValueError(
                "OpenAI does not support video input in this wrapper. "
                "Please use a Google Gemini model for video processing."
            )
        
        if self.api_type == "openai":
            # Pass the new FPS parameter
            return self._generate_openai(
                prompt,
                image_path=image_path,
                return_json=should_return_json,
                keep_history=keep_history,
                video_sample_fps=video_sample_fps,
            )
        elif self.api_type == "google":
            return self._generate_google(
                prompt,
                image_path=image_path,
                video_path=video_path,
                return_json=should_return_json,
                keep_history=keep_history,
            )
        else:
            self.logger.error("API type not properly initialized.")
            raise RuntimeError("API type not properly initialized.")

    def _generate_openai(
        self,
        prompt: str,
        image_path: Optional[str],
        return_json: bool,
        keep_history: bool,
        video_sample_fps: float,
    ) -> Any:
        messages = []
        if self.system_content:
            messages.append({"role": "system", "content": self.system_content})
            
        history_to_send = self.history if keep_history else []
        for msg in history_to_send:
            messages.append({"role": "assistant" if msg["role"] == "model" else msg["role"], "content": msg["content"]})
            
        # 1. Prepare base request and prompt
        user_content: List[Dict] = []
        final_prompt = prompt
        request_params = {
            "model": self.model_name, 
            "messages": messages, 
            "max_completion_tokens": int(os.getenv("GPT_MAX_TOKENS", "4096")) # Increased tokens for larger prompts
        }

        # 2. Modify prompt and params if JSON is requested
        if return_json:
            request_params["response_format"] = {"type": "json_object"}
            if "json" not in final_prompt.lower():
                final_prompt += "\n\nYou must return a valid JSON object."
        
        # 3. Add the (potentially modified) text part FIRST
        user_content.append({"type": "text", "text": final_prompt})
        
        transcript_text = "No audio processed."
        temp_audio_path = None

        # Image branch (OpenAI wrapper supports image, not video)
        if image_path:
            # --- Image Processing Branch ---
            self.logger.info(f"Processing static image: {image_path}")
            try:
                image_content = self._process_static_image(image_path) 
                user_content.append(image_content)
                self.logger.info("Static image successfully added to user content.")
            except Exception as e:
                self.logger.error(f"Error processing static image: {e}")
                return None
        
        messages.append({"role": "user", "content": user_content})

        try:
            self.logger.debug("Sending request to OpenAI API...")
            response = self._client.chat.completions.create(**request_params)
            response_content = response.choices[0].message.content
            self.logger.debug(f"Received response from OpenAI:{response_content}")
            
            if keep_history and response_content:
                history_prompt = f"{prompt} [Video: {os.path.basename(video_path)}]" if video_path else prompt
                self.history.append({"role": "user", "content": history_prompt})
                self.history.append({"role": "model", "content": response_content})
            
            if return_json and response_content:
                try:
                    self.logger.debug("Cleaning JSON response...")
                    cleaned_content = self._clean_json(response_content)
                    return json.loads(cleaned_content)
                except json.JSONDecodeError:
                    self.logger.warning(f"OpenAI response was not valid JSON after cleaning: {response_content}")
                    return response_content
            else:
                return response_content
            
        except Exception as e:
            self.logger.error(f"Error calling OpenAI: {e}")
            return None

    def _generate_google(
        self,
        prompt: str,
        image_path: Optional[str],
        video_path: Optional[str],
        return_json: bool,
        keep_history: bool,
    ) -> Any:
        # Build contents list for the request using the new Client API
        contents: List[Any] = []
        if self.system_content:
            try:
                contents.append(types.Content(role="system", parts=[self.system_content]))
            except Exception:
                contents.append(self.system_content)

        if keep_history and self.history:
            for msg in self.history:
                role = msg.get("role", "user")
                # Ensure role aligns with expected values: "user" or "model"
                if role == "assistant":
                    role = "model"
                try:
                    contents.append(types.Content(role=role, parts=[msg.get("content", "")]))
                except Exception:
                    contents.append(msg.get("content", ""))

        # Current user prompt, optionally combined with an image part.
        user_parts: List[Any] = []
        try:
            user_parts.append(types.Part(text=prompt))
        except Exception:
            # Fallback: let the client coerce the raw string prompt if needed.
            user_parts.append(prompt)

        if image_path:
            try:
                # Load image bytes and wrap as a Gemini Part.
                with open(image_path, "rb") as img_f:
                    img_bytes = img_f.read()

                ext = os.path.splitext(image_path)[1].lower()
                if ext in [".jpg", ".jpeg"]:
                    mime_type = "image/jpeg"
                elif ext == ".png":
                    mime_type = "image/png"
                elif ext == ".webp":
                    mime_type = "image/webp"
                elif ext == ".gif":
                    mime_type = "image/gif"
                else:
                    mime_type = "image/png"

                image_part = types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
                user_parts.append(image_part)
            except Exception as e:
                self.logger.error(f"Error preparing static image for Google: {e}")

        try:
            contents.append(types.Content(role="user", parts=user_parts))
        except Exception:
            contents.append(prompt)

        # Build generation config
        generation_config = None
        if return_json:
            try:
                generation_config = types.GenerateContentConfig(response_mime_type="application/json")
            except Exception:
                generation_config = {"response_mime_type": "application/json"}
        
        video_file = None
        preprocessed_local_path = None
        if video_path:
            self.logger.info("Uploading video to Google... this may take a moment.")
            try:
                # Optional local preprocessing (FPS/resize) before upload
                preprocessed_local_path = self._preprocess_video_for_gemini(video_path)
                upload_path = preprocessed_local_path or video_path

                # New Client API for file upload
                video_file = self._client.files.upload(file=upload_path)

                # Poll for ACTIVE state
                state_name = getattr(getattr(video_file, "state", None), "name", None) or getattr(video_file, "state", None)
                self.logger.info(f"File uploaded, waiting for 'ACTIVE' state (current: {state_name})...")
                while state_name != "ACTIVE":
                    time.sleep(2)
                    video_file = self._client.files.get(name=video_file.name)
                    state_name = getattr(getattr(video_file, "state", None), "name", None) or getattr(video_file, "state", None)
                    self.logger.debug(f"  ...current state: {state_name}")
                    if state_name == "FAILED":
                        self.logger.error(f"Video file processing failed: {state_name}")
                        raise Exception(f"Video file processing failed: {state_name}")

                self.logger.info("File is ACTIVE, sending prompt.")
                contents.append(video_file)

            except Exception as e:
                self.logger.error(f"Error uploading or processing video: {e}")
                # Optional: Clean up the failed file
                try:
                    if video_file:
                        self.logger.warning(f"Deleting failed/pending file: {video_file.name}")
                        self._client.files.delete(name=video_file.name)
                    if preprocessed_local_path and os.path.exists(preprocessed_local_path):
                        os.remove(preprocessed_local_path)
                except Exception:
                    pass
                return None

        try:
            self.logger.debug("Sending request to Google Gemini API (Client models.generate_content)...")
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=generation_config,
            )
            # New client response keeps .text for convenience
            response_content = getattr(response, "text", None)
            if response_content is None and hasattr(response, "candidates"):
                # Fallback: try to reconstruct text
                try:
                    response_content = response.candidates[0].content.parts[0].text
                except Exception:
                    response_content = None
            self.logger.debug("Received response from Google Gemini.") # <-- ADDED
            
            if keep_history:
                history_prompt = f"{prompt} [Video: {os.path.basename(video_path)}]" if video_path else prompt
                self.history.append({"role": "user", "content": history_prompt})
                self.history.append({"role": "model", "content": response_content})

            if return_json and response_content:
                try:
                    self.logger.debug("Cleaning JSON response...") # <-- ADDED
                    cleaned_content = self._clean_json(response_content)
                    return json.loads(cleaned_content)
                except json.JSONDecodeError:
                    self.logger.warning(f"Gemini response was not valid JSON after cleaning: {response_content}") # <-- REPLACED PRINT
                    return response_content
            else:
                return response_content
        except Exception as e:
            self.logger.error(f"Error calling Google Gemini: {e}") # <-- REPLACED PRINT
            return None
        finally:
            # Clean up uploaded file to avoid cluttering storage.
            try:
                if video_path and video_file:
                    state_name = getattr(getattr(video_file, "state", None), "name", None) or getattr(video_file, "state", None)
                    if state_name == "ACTIVE":
                        self.logger.info(f"Cleaning up uploaded file: {video_file.name}")
                        self._client.files.delete(name=video_file.name)
                if preprocessed_local_path and os.path.exists(preprocessed_local_path):
                    os.remove(preprocessed_local_path)
            except Exception:
                pass

# --- Example/Test Harness ---
# (Logger is used inside LLM_Model; this block focuses on exercising functionality.)
if __name__ == "__main__":
    def banner(title: str):
        print("\n" + "=" * 20 + f" {title} " + "=" * 20)

    
    sample_video_file = "data/sample.mp4"
    if not os.path.exists(sample_video_file):
    # if the video file does not exist then, 
    # Best-effort creation of a tiny sample video to enable video tests
        try:
            import numpy as np
            if cv2 is not None:
                width, height, fps, frames = 64, 64, 5, 20
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(sample_video_file, fourcc, fps, (width, height))
                for i in range(frames):
                    img = np.zeros((height, width, 3), dtype=np.uint8)
                    cv2.putText(img, f"F{i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    color = (i * 10 % 255, (i * 5) % 255, (i * 3) % 255)
                    cv2.rectangle(img, (i % width, i % height), (width - 1, height - 1), color, 2)
                    writer.write(img)
                writer.release()
        except Exception:
            # If creation fails, we'll just skip video tests later
            pass

    has_openai_key = bool(os.environ.get("OPENAI_API_KEY"))
    has_gemini_key = bool(os.environ.get("GOOGLE_API_KEY"))

    if not (has_openai_key or has_gemini_key):
        banner("SETUP WARNING")
        print("API keys not found. Set OPENAI_API_KEY and/or GOOGLE_API_KEY to run tests.")
    
    # Collect test results for quick visibility
    results: Dict[str, Any] = {}

    # ---- Text-only: Gemini (standard + JSON) ----
    if has_gemini_key:
        try:
            banner("Gemini Text: standard output")
            gemini_text = LLM_Model(
                "gemini-2.5-flash",
                system_content="You are a helpful assistant. Keep replies concise.",
                return_json=False,
            )
            res = gemini_text.generate("Say hi in one short sentence.")
            results["gemini_text_standard"] = res
            print(str(res)[:500])

            banner("Gemini Text: JSON output")
            gemini_json = LLM_Model(
                "gemini-2.5-flash",
                system_content="Return structured data when asked.",
                return_json=True,
            )
            res_json = gemini_json.generate(
                "Return a JSON object with keys: greeting (string) and lang (string).",
                return_json=True,
                keep_history=False,
            )
            results["gemini_text_json"] = res_json
            print(str(res_json)[:500])
        except Exception as e:
            print(f"Gemini text tests failed: {e}")

        # ---- History + clear_history test (Gemini) ----
        try:
            banner("Gemini: history + clear")
            gem_hist = LLM_Model("gemini-2.5-flash", system_content="Be brief.")
            a1 = gem_hist.generate("What is the capital of France?", keep_history=True)
            a2 = gem_hist.generate("Name a color on that country's flag.", keep_history=True)
            print("Turn 1:", str(a1)[:200])
            print("Turn 2:", str(a2)[:200])
            print("History length before clear:", len(gem_hist.history))
            gem_hist.clear_history()
            print("History length after clear:", len(gem_hist.history))
            results["gemini_history_len_after_clear"] = len(gem_hist.history)
        except Exception as e:
            print(f"Gemini history tests failed: {e}")

    # ---- Text-only: OpenAI (standard + JSON) ----
    if has_openai_key:
        try:
            banner("OpenAI Text: standard output")
            oa_text = LLM_Model("gpt-5", system_content="Be concise.", return_json=False)
            res = oa_text.generate("Give me a random fun fact in one sentence.")
            results["openai_text_standard"] = res
            print(str(res)[:500])

            banner("OpenAI Text: JSON output")
            oa_json = LLM_Model("gpt-5", system_content="Return JSON when asked.", return_json=True)
            res_json = oa_json.generate(
                "Return a JSON object: {\"animal\": string, \"legs\": number}.",
                return_json=True,
            )
            results["openai_text_json"] = res_json
            print(str(res_json)[:500])
        except Exception as e:
            print(f"OpenAI text tests failed: {e}")

    # ---- Image + Video: Gemini + OpenAI ----
    sample_image_file = "data/samples/sample.png"

    if has_gemini_key and os.path.exists(sample_image_file):
        try:
            banner("Gemini: image + text")
            gem_image = LLM_Model(
                "gemini-2.5-flash",
                system_content="If an image is present, briefly describe what you see.",
            )
            r_img = gem_image.generate(
                "Describe the image in one sentence.",
                image_path=sample_image_file,
            )
            results["gemini_image"] = r_img
            print(str(r_img)[:500])
        except Exception as e:
            print(f"Gemini image test failed: {e}")

    if has_openai_key and os.path.exists(sample_image_file):
        try:
            banner("OpenAI: image + text")
            oa_image = LLM_Model(
                "gpt-5",
                system_content="If an image is present, briefly describe what you see.",
            )
            r_img = oa_image.generate(
                "Describe the image in one sentence.",
                image_path=sample_image_file,
            )
            results["openai_image"] = r_img
            print(str(r_img)[:500])
        except Exception as e:
            print(f"OpenAI image test failed: {e}")

    # ---- Video: Gemini + OpenAI ----
    if os.path.exists(sample_video_file):
        # Gemini video
        if has_gemini_key:
            try:
                banner("Gemini: video + text")
                gem_video = LLM_Model(
                    "gemini-2.5-flash",
                    system_content="If video present, briefly describe what you see.",
                )
                r = gem_video.generate("Describe the video in one sentence.", video_path=sample_video_file)
                results["gemini_video"] = r
                print(str(r)[:500])
            except Exception as e:
                print(f"Gemini video test failed: {e}")

        # OpenAI video
        if has_openai_key:
            try:
                banner("OpenAI: video + text")
                oa_video = LLM_Model(
                    "gpt-5",
                    system_content="Summarize the provided visual content succinctly.",
                )
                r = oa_video.generate(
                    "Summarize the video.",
                    video_path=sample_video_file,
                    video_sample_fps=2.0,
                )
                results["openai_video"] = r
                print(str(r)[:500])
            except Exception as e:
                print(f"OpenAI video test failed: {e}")
    else:
        banner("Video Skipped")
        print(f"No video at '{sample_video_file}'. Skipping video tests.")

    banner("DONE")
    # Light summary keys only (avoid dumping large responses)
    print("Completed test groups:", ", ".join(sorted(results.keys())))
