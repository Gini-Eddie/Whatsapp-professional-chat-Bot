import os
import logging
from fastapi import FastAPI, Form, Response, HTTPException, Request
from twilio.twiml.messaging_response import MessagingResponse
from twilio.request_validator import RequestValidator # For security (optional but recommended)
import google.generativeai as genai
from pypdf import PdfReader
import requests
from dotenv import load_dotenv

# --- Configuration & Initialization ---
load_dotenv() # Load environment variables from .env file

app = FastAPI()

# Twilio Credentials (loaded from environment variables)
twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID")
twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN")
# Optional: Twilio Request Validator for security - replace 'your_webhook_url' with your deployed URL later
# validator = RequestValidator(twilio_auth_token)

# Gemini API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

# Basic State Management (In-memory dictionary)
user_states = {}

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Helper Functions ---

def download_twilio_media(media_url: str, message_sid: str) -> str | None:
    """Downloads media from Twilio URL using Basic Auth and saves temporarily."""
    try:
        response = requests.get(
            media_url,
            auth=(twilio_account_sid, twilio_auth_token), # Basic Auth
            stream=True # Allows downloading large files
        )
        response.raise_for_status()

        # Create a temporary filename
        file_extension = ".pdf" # Assuming PDF for now
        temp_file_path = f"/tmp/{message_sid}{file_extension}" # Use /tmp or a dedicated directory

        with open(temp_file_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Successfully downloaded media to {temp_file_path}")
        return temp_file_path
    except requests.exceptions.RequestException as e:
        logger.error(f"Error downloading Twilio media: {e}")
        return None
    except Exception as e:
        logger.error(f"Error saving media file: {e}")
        return None


def extract_pdf_text(pdf_path: str) -> str | None:
    """Extracts text content from a PDF file."""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n" # Add newline between pages
        logger.info(f"Successfully extracted text from {pdf_path}")
        # Clean up the temporary file after extraction
        try:
            os.remove(pdf_path)
            logger.info(f"Removed temporary file: {pdf_path}")
        except OSError as e:
            logger.error(f"Error removing temporary file {pdf_path}: {e}")
        return text.strip() if text else None
    except Exception as e:
        logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
        return None


def call_gemini(prompt: str) -> str:
    """Sends a prompt to the configured Gemini model and returns the response."""
    try:
        response = gemini_model.generate_content(prompt)
        # Handle potential safety blocks or empty responses
        if response.parts:
             return response.text
        else:
             logger.warning("Gemini response was empty or blocked.")
             # You might want to inspect response.prompt_feedback here
             return "Sorry, I couldn't generate a response for that. It might have triggered a safety filter."
    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        return "Sorry, I encountered an error trying to process your request with the AI."


def generate_gemini_prompt(intent: str, user_text: str) -> str:
    """Creates the specific prompt for Gemini based on the user's intent."""
    if intent == "advice":
        return f"You are a helpful professional assistant. Answer the following career/workplace question concisely and professionally:\n\nQuestion: {user_text}"
    elif intent == "review_email_text":
        return f"You are a professional communication expert. Review the following email draft provided as text. Provide feedback on clarity, conciseness, tone, grammar, and suggest improvements. Structure your feedback clearly using bullet points under headings 'Strengths:' and 'Suggestions:'. Keep the total response under 1000 tokens.\n\nEmail draft:\n```\n{user_text}\n```"
    elif intent == "review_cv_text":
         return f"You are an expert CV/resume reviewer. Analyze the following CV text (extracted from a PDF, formatting may be lost). Provide feedback on impactful language, action verbs, quantifiable results (if present), clarity, and conciseness. Suggest improvements. Structure your feedback clearly using bullet points under headings 'Strengths:' and 'Suggestions:'. Keep the total response under 1000 tokens.\n\nCV text:\n```\n{user_text}\n```"
    else:
        # Default or fallback prompt
        return f"You are a helpful professional assistant. Respond helpfully to the following user input: {user_text}"


def create_twilio_response(reply_text: str) -> Response:
    """Builds the TwiML response for Twilio."""
    response = MessagingResponse()
    response.message(reply_text)
    return Response(content=str(response), media_type="application/xml")


# --- FastAPI Endpoints ---

@app.post("/webhook")
async def chat(
    request: Request, # Need request object to access form data easily
    From: str = Form(...), # Sender's WhatsApp number
    MessageSid: str = Form(...), # Unique ID for this message
    NumMedia: int = Form(0) # Number of media items attached (default 0)
):
    """Handles incoming messages and media from Twilio."""

    # Optional Security Check: Validate the request came from Twilio
    # form_data = await request.form()
    # if not validator.validate(str(request.url), form_data, request.headers.get('X-Twilio-Signature', '')):
    #     logger.warning("Twilio signature validation failed.")
    #     raise HTTPException(status_code=403, detail="Request not from Twilio")

    # Get message body if it exists
    Body = (await request.form()).get('Body', '').strip() # Get body text safely

    reply_text = "An unexpected error occurred." # Default error message
    current_state = user_states.get(From)

    logger.info(f"Received request from {From}. State: {current_state}. NumMedia: {NumMedia}. Body: '{Body}'")

    # --- Logic ---

    # 1. Check for Incoming Media (PDF)
    if NumMedia > 0:
        media_url = (await request.form()).get('MediaUrl0')
        media_type = (await request.form()).get('MediaContentType0')

        if media_type == 'application/pdf' and media_url:
            logger.info(f"Received PDF from {From} at {media_url}")

            if current_state == "waiting_cv_pdf":
                intent = "review_cv_text"
                state_to_clear = True
            elif current_state == "waiting_email_pdf":
                intent = "review_email_text"
                state_to_clear = True
            else:
                reply_text = "I received a PDF, but wasn't expecting one. Please tell me what you'd like me to do first (e.g., 'review cv pdf')."
                return create_twilio_response(reply_text)

            # Process the PDF
            temp_pdf_path = download_twilio_media(media_url, MessageSid)
            if temp_pdf_path:
                extracted_text = extract_pdf_text(temp_pdf_path)
                if extracted_text:
                    prompt = generate_gemini_prompt(intent, extracted_text)
                    reply_text = call_gemini(prompt)
                else:
                    reply_text = "Sorry, I couldn't extract text from the PDF you sent. It might be an image-based PDF or corrupted."
            else:
                reply_text = "Sorry, I couldn't download the PDF you sent."

            if state_to_clear:
                user_states.pop(From, None) # Clear state after processing
                logger.info(f"Cleared state for {From}")

            return create_twilio_response(reply_text)

        else:
            # Handle non-PDF media or errors
            logger.warning(f"Received unsupported media type: {media_type} or no URL.")
            reply_text = "Sorry, I can only process PDF files or text messages right now."
            if current_state: # Clear state if they send wrong file type
                user_states.pop(From, None)
                logger.info(f"Cleared state for {From} due to unsupported media.")
            return create_twilio_response(reply_text)

    # 2. Handle Text Messages if no media was processed
    elif Body: # Only process if there's text content
        body_lower = Body.lower()

        # Check commands that change state
        if body_lower == "review cv pdf":
            user_states[From] = "waiting_cv_pdf"
            reply_text = "Okay, please upload your CV as a PDF document now."
            logger.info(f"Set state for {From} to waiting_cv_pdf")
        elif body_lower == "review email pdf":
            user_states[From] = "waiting_email_pdf"
            reply_text = "Okay, please upload the email as a PDF document now."
            logger.info(f"Set state for {From} to waiting_email_pdf")

        # Check commands that trigger immediate action
        elif body_lower.startswith("review email:"):
            email_text = Body[len("review email:"):].strip()
            if email_text:
                prompt = generate_gemini_prompt("review_email_text", email_text)
                reply_text = call_gemini(prompt)
            else:
                reply_text = "Please provide the email text after 'review email:'."
        elif body_lower.startswith("advice:"):
            advice_query = Body[len("advice:"):].strip()
            if advice_query:
                prompt = generate_gemini_prompt("advice", advice_query)
                reply_text = call_gemini(prompt)
            else:
                reply_text = "Please provide your question after 'advice:'."
        elif body_lower in ["help", "hi", "hello"]:
             reply_text = ("Hi! I'm your professional assistant powered by Gemini.\n"
                           "I can:\n"
                           "- Offer career advice (`advice: [your question]`)\n"
                           "- Review emails (paste text: `review email: [email text]` or upload PDF: `review email pdf`)\n"
                           "- Review CVs (upload PDF only: `review cv pdf`)\n\n"
                           "How can I help?")
        else:
            # Default behavior if no command recognized
            # Let's default to treating it as an advice question
            logger.info("No specific command recognized, treating as general advice query.")
            prompt = generate_gemini_prompt("advice", Body)
            reply_text = call_gemini(prompt)

        return create_twilio_response(reply_text)

    # 3. Handle Empty Messages or Messages with only unsupported media
    else:
        logger.info("Received empty message or only unsupported media.")
        reply_text = "Sorry, I didn't receive any text or a valid PDF. How can I help? (Type 'help' for options)"
        return create_twilio_response(reply_text)


@app.get("/")
def read_root():
    """Basic endpoint to check if the server is running."""
    return {"status": "Twilio bot is running"}

# --- Run the app (for local development) ---
if __name__ == "__main__":
    import uvicorn
    # Use reload=True only for development
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)