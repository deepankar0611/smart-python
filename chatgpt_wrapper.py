import os
import json
import requests
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
import uvicorn
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Configuration
SERVICE_URL = os.environ.get("SERVICE_URL", "http://localhost:8000")
ASSISTANT_ID = os.environ.get("OPENAI_ASSISTANT_ID")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# Initialize OpenAI client with error handling
client = None
if OPENAI_API_KEY:
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        print("OpenAI client initialized successfully")
    except Exception as e:
        print(f"Warning: Failed to initialize OpenAI client: {e}")
        client = None
else:
    print("Warning: OPENAI_API_KEY environment variable not set")
    print("Please set your OpenAI API key using one of these methods:")
    print("1. Set environment variable: set OPENAI_API_KEY=your_api_key_here")
    print("2. Create a .env file with: OPENAI_API_KEY=your_api_key_here")
    print("3. Pass it as a command line argument")

# FastAPI app for the ChatGPT wrapper
app = FastAPI(title="ChatGPT Product Matcher Assistant")

# Pydantic models
class ChatRequest(BaseModel):
    message: str = Field(..., description="Natural language description of the product you want to match")
    conversation_history: Optional[List[Dict[str, str]]] = Field(default_factory=list, description="Previous conversation messages")

class ChatResponse(BaseModel):
    response: str = Field(..., description="Natural language response from the assistant")
    structured_data: Optional[Dict[str, Any]] = Field(None, description="Structured data sent to the service")
    service_response: Optional[List[Dict[str, Any]]] = Field(None, description="Raw response from the product matching service")

# Note: System prompt is configured in the OpenAI Assistant on the platform

def ensure_required_fields(data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all required fields for ProductRequest are present with default values"""
    # Default values for required fields
    defaults = {
        "grade": None,
        "shape": None,
        "thickness": None,
        "quantity": None,
        "dimensions": {},
        "gauge": None,
        "notes": None,
        "needs_clarification": False,
        "clarification_prompt": None
    }
    
    # Merge with provided data, keeping provided values
    result = defaults.copy()
    result.update(data)
    
    # Ensure dimensions is a dict
    if result["dimensions"] is None:
        result["dimensions"] = {}
    
    print(f"DEBUG: Ensured required fields: {json.dumps(result, indent=2)}")
    return result

def extract_structured_data(user_message: str, conversation_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
    """Use OpenAI Assistant to extract structured data from natural language input"""
    
    if not client:
        print("Warning: OpenAI client not initialized, falling back to chat completions")
        return extract_structured_data_fallback(user_message, conversation_history)
    
    if not ASSISTANT_ID:
        print("Warning: OPENAI_ASSISTANT_ID not set, falling back to chat completions")
        return extract_structured_data_fallback(user_message, conversation_history)
    
    try:
        # Create a thread
        thread = client.beta.threads.create()
        
        # Add the user message to the thread
        client.beta.threads.messages.create(
            thread_id=thread.id,
            role="user",
            content=user_message
        )
        
        # Run the assistant
        run = client.beta.threads.runs.create(
            thread_id=thread.id,
            assistant_id=ASSISTANT_ID
        )
        
        # Wait for the run to complete
        while True:
            run_status = client.beta.threads.runs.retrieve(
                thread_id=thread.id,
                run_id=run.id
            )
            
            if run_status.status == 'completed':
                break
            elif run_status.status == 'failed':
                print(f"Assistant run failed: {run_status.last_error}")
                return {}
            elif run_status.status == 'requires_action':
                print("Assistant requires action - not supported in this implementation")
                return {}
            
            import time
            time.sleep(1)
        
        # Get the assistant's response
        messages = client.beta.threads.messages.list(thread_id=thread.id)
        
        # Find the assistant's response (most recent message from assistant)
        assistant_message = None
        for message in messages.data:
            if message.role == "assistant":
                assistant_message = message
                break
        
        if not assistant_message:
            return {}
        
        # Extract content from the message
        content = ""
        for content_block in assistant_message.content:
            if content_block.type == "text":
                content += content_block.text.value
        
        # Debug: Print raw GPT response
        print(f"DEBUG: Raw GPT response: {content}")
        
        # Try to parse JSON from the response
        try:
            # Look for JSON in the response - handle both object and array formats
            start_idx = content.find('[')
            if start_idx == -1:
                start_idx = content.find('{')
            
            if start_idx != -1:
                # Find the matching closing bracket/brace
                if content[start_idx] == '[':
                    # Find matching closing bracket for array
                    bracket_count = 0
                    end_idx = start_idx
                    for i in range(start_idx, len(content)):
                        if content[i] == '[':
                            bracket_count += 1
                        elif content[i] == ']':
                            bracket_count -= 1
                            if bracket_count == 0:
                                end_idx = i + 1
                                break
                else:
                    # Find matching closing brace for object
                    brace_count = 0
                    end_idx = start_idx
                    for i in range(start_idx, len(content)):
                        if content[i] == '{':
                            brace_count += 1
                        elif content[i] == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                end_idx = i + 1
                                break
                
                json_str = content[start_idx:end_idx]
                print(f"DEBUG: Extracted JSON string: {json_str}")
                structured_data = json.loads(json_str)
                
                # Handle direct array response from GPT
                if isinstance(structured_data, list):
                    # If structured_data is already a list, ensure required fields for each item
                    result = [ensure_required_fields(product) for product in structured_data]
                    print(f"DEBUG: Structured data was already a list: {json.dumps(result, indent=2)}")
                    return result
                elif "products" in structured_data and isinstance(structured_data["products"], list) and len(structured_data["products"]) > 0:
                    # Return the full products array with required fields for each product
                    result = [ensure_required_fields(product) for product in structured_data["products"]]
                    print(f"DEBUG: Returning full products array with required fields: {json.dumps(result, indent=2)}")
                    return result
                else:
                    # Return the data as-is if it's already flat
                    print(f"DEBUG: Using flat structured data: {json.dumps(structured_data, indent=2)}")
                    return [ensure_required_fields(structured_data)]
            else:
                # If no JSON found, return empty structure
                print("DEBUG: No JSON found in GPT response")
                return {}
                
        except json.JSONDecodeError as e:
            # If JSON parsing fails, return empty structure
            print(f"DEBUG: JSON decode error: {e}")
            return {}
            
    except Exception as e:
        print(f"Error calling OpenAI Assistant API: {e}")
        return extract_structured_data_fallback(user_message, conversation_history)

def extract_structured_data_fallback(user_message: str, conversation_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
    """Fallback method using chat completions if assistant is not available"""
    
    # Simple fallback - return empty structure if no assistant ID
    print("Warning: No OpenAI Assistant ID configured, cannot process request")
    return {}

def call_product_service(structured_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Call the existing product matching service"""
    try:
        # Prepare the request payload - structured_data is now an array
        payload = structured_data
        
        # Debug: Print what we're sending
        print(f"DEBUG: Sending payload to service: {json.dumps(payload, indent=2)}")
        
        # Make the request to the service
        response = requests.post(
            f"{SERVICE_URL}/match-products",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            # Debug: Print error response
            error_detail = response.text if response.text else "No error details"
            print(f"DEBUG: Service error response: {error_detail}")
            return {"error": f"Service returned status code {response.status_code}: {error_detail}"}
            
    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to call service: {str(e)}"}

def generate_user_response(service_response: List[Dict[str, Any]], original_message: str) -> str:
    """Generate a natural language response for the user based on service results"""
    
    if not service_response or len(service_response) == 0:
        return "I couldn't process your request. Please try providing more specific details about the product you're looking for."
    
    result = service_response[0]
    
    # Check if we got a match
    if result.get("match_pass") == "exact":
        internal_ref = result.get("internal_ref")
        grade = result.get("grade", "the specified grade")
        shape = result.get("shape", "product")
        
        response = f"Great! I found an exact match for your {shape.lower()} in {grade}. "
        response += f"The internal reference is: {internal_ref}"
        
        if result.get("notes"):
            response += f"\n\nNote: {result['notes']}"
            
    elif result.get("match_pass") == "partial":
        internal_ref = result.get("internal_ref")
        score = result.get("score", 0)
        notes = result.get("notes", "")
        
        response = f"I found a partial match (confidence: {score:.1%}). "
        response += f"The closest internal reference is: {internal_ref}"
        
        if notes:
            response += f"\n\nNote: {notes}"
            
        if result.get("alternatives"):
            response += "\n\nAlternative options:"
            for alt in result["alternatives"]:
                response += f"\n- {alt['internal_ref']}: {alt['reason']}"
                
    else:
        response = "I couldn't find a good match for your request. "
        
        if result.get("clarification_prompt"):
            response += f"\n\n{result['clarification_prompt']}"
        elif result.get("notes"):
            response += f"\n\n{result['notes']}"
        else:
            response += "Please try providing more specific details about the product specifications."
    
    return response

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint that processes natural language and returns results"""
    
    try:
        # Step 1: Extract structured data from natural language
        products_array = extract_structured_data(request.message, request.conversation_history)
        
        if not products_array or len(products_array) == 0:
            return ChatResponse(
                response="I'm having trouble understanding your request. Could you please provide more specific details about the product you're looking for?",
                structured_data=None,
                service_response=None
            )
        
        # Step 2: Call the product matching service
        service_response = call_product_service(products_array)
        
        if "error" in service_response:
            return ChatResponse(
                response=f"Sorry, I encountered an error while processing your request: {service_response['error']}",
                structured_data=structured_data,
                service_response=service_response
            )
        
        # Step 3: Generate natural language response
        user_response = generate_user_response(service_response, request.message)
        
        return ChatResponse(
            response=user_response,
            structured_data=products_array[0] if products_array else None,
            service_response=service_response
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/gpt-only", response_model=List[Dict[str, Any]])
async def gpt_only_endpoint(request: ChatRequest):
    """Endpoint that returns only the GPT/Assistant response without calling the product service"""
    
    try:
        # Get only the structured data from GPT/Assistant (now returns array)
        products_array = extract_structured_data(request.message, request.conversation_history)
        
        # Debug: Print what we got from GPT
        print(f"DEBUG: Products array from GPT: {json.dumps(products_array, indent=2)}")
        print(f"DEBUG: Type of products_array: {type(products_array)}")
        print(f"DEBUG: Length of products_array: {len(products_array) if isinstance(products_array, list) else 'not a list'}")
        
        # Return the products array directly
        return products_array if products_array else []
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "ChatGPT Product Matcher Assistant"}

@app.get("/openapi.yaml")
async def get_openapi_spec():
    """Serve the OpenAPI specification"""
    try:
        with open("openapi.yaml", "r") as f:
            content = f.read()
        return Response(content=content, media_type="application/x-yaml")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="OpenAPI specification not found")

@app.get("/")
async def root():
    """Root endpoint with links to documentation"""
    return {
        "message": "ChatGPT Product Matcher Assistant API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "/chat",
            "health": "/health",
            "openapi_spec": "/openapi.yaml",
            "swagger_ui": "/docs",
            "redoc": "/redoc"
        },
        "documentation": {
            "swagger_ui": "http://localhost:8001/docs",
            "redoc": "http://localhost:8001/redoc",
            "openapi_assistant": "http://localhost:8001/openapi_assistant.html"
        }
    }

if __name__ == "__main__":
    uvicorn.run("chatgpt_wrapper:app", host="0.0.0.0", port=8001, reload=True) 