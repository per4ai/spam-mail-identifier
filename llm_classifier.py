import requests
import json

class LLMClassifier:
    def __init__(self, model_name="llama3", base_url="http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url

    def analyze_email(self, email_text, entities=None):
        """
        Sends the email text to the local Ollama instance for analysis.
        Dynamically chooses between Chat API and Generate API based on the model.
        """
        
        # Format entities for the prompt
        entity_context = ""
        if entities:
            entity_context = "DETECTED ENTITIES (Named Entity Recognition):\n"
            for label, values in entities.items():
                entity_context += f"- {label}: {', '.join(values)}\n"
            entity_context += "\nUse these entities to understand the context (e.g., ORG=Company, PERSON=Sender/Receiver)."

        # Updated instructions: Generic Corporate Context (No hardcoded company names)
        instructions = f"""
        You are an expert cybersecurity analyst. 
        Analyze the following email content and determine if it is SPAM or HAM (Legitimate).
        
        CONTEXT AWARENESS (Corporate Environment):
        - The email is likely from a professional business context.
        - Distinguish between "Internal Business Communication" (HAM) and "External Attacks" (SPAM).
        
        {entity_context}
        
        SIGNS OF HAM (Legitimate):
        - Short, direct, or aggressive directives from management (e.g., "Do this now").
        - Financial terms, meeting schedules, legal jargon, or project updates.
        - Informal language or typos between known colleagues.
        
        SIGNS OF SPAM (Malicious):
        - Generic greetings (e.g., "Dear Customer") combined with extreme urgency.
        - Requests for credentials, passwords, or immediate wire transfers to unknown accounts.
        - Mismatched links (text says one thing, URL goes elsewhere).
        - Offers that are too good to be true (Lottery, Inheritance).
        
        Provide your response in the following JSON format:
        {{
            "reasoning": "A short explanation of why you made this decision.",
            "classification": "SPAM" or "HAM",
            "confidence": "High" or "Medium" or "Low"
        }}
        Only provide the JSON.
        """

        # Llama models (especially 3.1/3.2) often follow ChatGPT standard (Chat API)
        # Gemma and others might work better with the raw Generate API
        if "llama" in self.model_name.lower():
            return self._analyze_with_chat(email_text, instructions)
        else:
            return self._analyze_with_generate(email_text, instructions)

    def chat(self, messages):
        """
        Sends a chat history to the model and returns the text response.
        Used for follow-up questions.
        """
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json()['message']['content']
        except Exception as e:
            return f"Error: {str(e)}"

    def _analyze_with_chat(self, email_text, system_instruction):
        url = f"{self.base_url}/api/chat"
        
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_instruction
                },
                {
                    "role": "user",
                    "content": f"Email Content:\n\"{email_text}\""
                }
            ],
            "stream": False,
            "format": "json" 
        }
        
        return self._send_request(url, payload, is_chat=True)

    def _analyze_with_generate(self, email_text, system_instruction):
        url = f"{self.base_url}/api/generate"
        
        # Combine instructions and content for the generate API
        prompt = f"""
        {system_instruction}
        
        Email Content:
        "{email_text}"
        """

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json" 
        }
        
        return self._send_request(url, payload, is_chat=False)

    def _send_request(self, url, payload, is_chat):
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            
            if is_chat:
                # Chat API returns content in message.content
                content = result['message']['content']
            else:
                # Generate API returns content in response
                content = result['response']

            analysis = json.loads(content)
            return analysis
            
        except requests.exceptions.ConnectionError:
            return {
                "classification": "Error",
                "confidence": "N/A",
                "reasoning": "Could not connect to Ollama. Is it running?"
            }
        except Exception as e:
            return {
                "classification": "Error",
                "confidence": "N/A",
                "reasoning": f"An error occurred: {str(e)}"
            }
