import requests
import json
import os

class LLMClassifier:
    def __init__(self, model_name="llama3", base_url="http://localhost:11434", provider="local"):
        self.model_name = model_name
        self.base_url = base_url
        self.provider = provider  # 'local' or 'groq'
        # Try to get key from env, fallback to hardcoded (NOT RECOMMENDED FOR PROD)
        self.api_key = os.environ.get("GROQ_API_KEY", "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")

    def analyze_email(self, email_text, entities=None, routing_dept=None, routing_keywords=None):
        """
        Sends the email text to the LLM for analysis.
        Supports both local Ollama and external Groq API.
        """
        # Re-fetch API key in case it was set after initialization
        if not self.api_key:
            self.api_key = os.environ.get("GROQ_API_KEY", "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")
        
        # Format entities for the prompt
        entity_context = ""
        if entities:
            entity_context = "DETECTED ENTITIES (Named Entity Recognition):\n"
            for label, values in entities.items():
                entity_context += f"- {label}: {', '.join(values)}\n"
            entity_context += "\nUse these entities to understand the context (e.g., ORG=Company, PERSON=Sender/Receiver)."

        # Format routing context
        routing_context = ""
        if routing_dept:
            routing_context = f"ROUTING CONTEXT: This email was automatically routed to the '{routing_dept}' department based on keywords."
            if routing_keywords:
                routing_context += f"\nKeywords triggering this route: {', '.join(routing_keywords)}"

        # Updated instructions: Generic Corporate Context (No hardcoded company names)
        instructions = f"""
        You are an expert cybersecurity analyst. 
        Analyze the following email content and determine if it is SPAM or HAM (Legitimate).
        
        CONTEXT AWARENESS (Corporate Environment):
        - The email is likely from a professional business context.
        - Distinguish between "Internal Business Communication" (HAM) and "External Attacks" (SPAM).
        
        {entity_context}
        
        {routing_context}
        
        SIGNS OF HAM (Legitimate):
        - Short, direct, or aggressive directives from management (e.g., "Do this now").
        - Financial terms, meeting schedules, legal jargon, or project updates.
        - Informal language or typos between known colleagues.
        - If the email was routed to a specific department (e.g., Finance, HR) and contains relevant keywords (e.g., invoice, resume), it is highly likely to be legitimate business correspondence.
        
        SIGNS OF SPAM (Malicious):
        - Generic greetings (e.g., "Dear Customer") combined with extreme urgency.
        - Requests for credentials, passwords, or immediate wire transfers to unknown accounts.
        - Mismatched links (text says one thing, URL goes elsewhere).
        - Offers that are too good to be true (Lottery, Inheritance).
        
        Provide your response in the following JSON format:
        {{
            "summary": "A concise, one-sentence summary of the email's core message.",
            "reasoning": "A short explanation of why you made this decision.",
            "classification": "SPAM" or "HAM",
            "confidence": "High" or "Medium" or "Low"
        }}
        Only provide the JSON.
        """

        if self.provider == "groq":
            analysis = self._analyze_with_groq(email_text, instructions)
        else:
            # Local Ollama Logic
            if "llama" in self.model_name.lower():
                analysis = self._analyze_with_chat(email_text, instructions)
            else:
                analysis = self._analyze_with_generate(email_text, instructions)

        # Calculate quality metrics on the generated reasoning
        if "reasoning" in analysis:
            analysis["metrics"] = self._calculate_quality_metrics(analysis["reasoning"])
            
        return analysis

    def chat(self, messages):
        """
        Sends a chat history to the model and returns the text response.
        Used for follow-up questions.
        """
        # Re-fetch API key in case it was set after initialization
        if not self.api_key:
            self.api_key = os.environ.get("GROQ_API_KEY", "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")

        if self.provider == "groq":
            return self._chat_with_groq(messages)
            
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

    def _analyze_with_groq(self, email_text, system_instruction):
        if not self.api_key:
            return {
                "classification": "Error",
                "confidence": "N/A",
                "reasoning": "Groq API Key not found. Please set GROQ_API_KEY environment variable."
            }

        url = "https://api.groq.com/openai/v1/chat/completions"
        
        payload = {
            "model": self.model_name, # e.g., "llama3-8b-8192"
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
            "response_format": {"type": "json_object"}
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers)
            
            # Handle rate limits specifically
            if response.status_code == 429:
                return {
                    "classification": "Error",
                    "confidence": "N/A",
                    "reasoning": "Groq Rate Limit Exceeded. Please try again later or switch to a smaller model."
                }
                
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content']
            return json.loads(content)
        except Exception as e:
            return {
                "classification": "Error",
                "confidence": "N/A",
                "reasoning": f"Groq Error: {str(e)}"
            }

    def _chat_with_groq(self, messages):
        if not self.api_key:
            return "Error: Groq API Key not found."

        url = "https://api.groq.com/openai/v1/chat/completions"
        
        payload = {
            "model": self.model_name,
            "messages": messages
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers)
            
            if response.status_code == 429:
                return "Error: Groq Rate Limit Exceeded. Please try again later."

            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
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

    def _calculate_quality_metrics(self, text):
        """
        Calculates reference-free quality metrics for the generated text.
        - Lexical Diversity: Proxy for synonym use and vocabulary richness.
        """
        if not text:
            return {"lexical_diversity": 0, "word_count": 0}
            
        tokens = text.lower().split()
        if not tokens:
            return {"lexical_diversity": 0, "word_count": 0}
            
        # Type-Token Ratio (TTR): Unique words / Total words
        ttr = len(set(tokens)) / len(tokens)
        return {"lexical_diversity": round(ttr, 2), "word_count": len(tokens)}
