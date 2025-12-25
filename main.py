import gradio as gr
from classifier import SpamClassifier
from llm_classifier import LLMClassifier
import json

# Initialize classifiers
# Ensure data/emails.csv exists before running
nb_classifier = SpamClassifier()
llm_classifier = LLMClassifier()

def classify_email(text, model_name, use_llm):
    # 1. Fast Prediction (Naive Bayes)
    nb_result = nb_classifier.predict(text)
    
    llm_output = "LLM Analysis Skipped"
    
    # 2. Deep Analysis (LLM) - Optional
    if use_llm:
        # Update model name if changed
        llm_classifier.model_name = model_name
        
        analysis = llm_classifier.analyze_email(text)
        
        # Format the output nicely
        if analysis.get("classification") == "Error":
            llm_output = f"Error: {analysis.get('reasoning')}"
        else:
            llm_output = (
                f"Decision: {analysis.get('classification')}\n"
                f"Confidence: {analysis.get('confidence')}\n"
                f"Reasoning: {analysis.get('reasoning')}"
            )
            
    return nb_result, llm_output

def main():
    with gr.Blocks(title="Spam Mail Identifier") as iface:
        gr.Markdown("# Hybrid Spam Mail Identifier")
        gr.Markdown("Compare traditional Machine Learning (Naive Bayes) with a Local LLM.")
        
        with gr.Row():
            with gr.Column():
                input_text = gr.Textbox(
                    lines=10, 
                    placeholder="Enter email content here...", 
                    label="Email Content"
                )
                
                with gr.Row():
                    use_llm_checkbox = gr.Checkbox(label="Use Local LLM", value=True)
                    model_dropdown = gr.Dropdown(
                        choices=["llama3.1","llama3.2", "mistral", "phi3", "gemma3:1b", "gemma3:4b"],
                        value="llama3.2",
                        label="Ollama Model"
                    )
                
                submit_btn = gr.Button("Analyze Email", variant="primary")
            
            with gr.Column():
                nb_output = gr.Textbox(label="Fast Model (Naive Bayes)", lines=2)
                llm_output = gr.Textbox(label="Deep Analysis (Local LLM)", lines=10)
        
        # Examples
        gr.Examples(
            examples=[
                ["Subject: meeting. Hi, let's meet tomorrow at 10am."],
                ["Subject: YOU HAVE WON A LOTTERY! CLICK HERE TO CLAIM PRIZE!"],
                ["Dear user, your account security has been compromised. Please click this link to reset your password immediately."]
            ],
            inputs=[input_text]
        )

        # Event listener
        submit_btn.click(
            fn=classify_email,
            inputs=[input_text, model_dropdown, use_llm_checkbox],
            outputs=[nb_output, llm_output]
        )

    iface.launch()

if __name__ == '__main__':
    main()
