import requests
import json

class LLMClassifier:
    def __init__(self, model_name="llama3", api_url="http://localhost:11434/api/generate"):
        self.model_name = model_name
        self.api_url = api_url

    def analyze_email(self, email_text):
        """
        Sends the email text to the local Ollama instance for analysis.
        """
        prompt = f"""
        You are an expert cybersecurity analyst. 
        Analyze the following email content and determine if it is SPAM or HAM (Legitimate).
        
        Email Content:
        "{email_text}"
        
        Provide your response in the following JSON format:
        {{
            "classification": "SPAM" or "HAM",
            "confidence": "High" or "Medium" or "Low",
            "reasoning": "A short explanation of why you made this decision."
        }}
        Only provide the JSON.
        """

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json" 
        }

        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            result = response.json()
            
            # Parse the 'response' field from Ollama
            analysis = json.loads(result['response'])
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
