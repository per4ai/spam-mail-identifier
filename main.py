import gradio as gr
import pandas as pd
from classifier import SpamClassifier
from llm_classifier import LLMClassifier

# Initialize classifiers
# Ensure data/emails.csv exists before running
nb_classifier = SpamClassifier()
llm_classifier = LLMClassifier()

def classify_email(text, model_name, use_llm):
    # 1. Fast Prediction (Naive Bayes) + NER
    nb_result_text, entities = nb_classifier.predict(text)
    
    # Format NER output
    ner_output = "Detected Entities:\n"
    if entities:
        for label, values in entities.items():
            ner_output += f"- {label}: {', '.join(values)}\n"
    else:
        ner_output += "None found."
    
    nb_final_output = f"Prediction: {nb_result_text}\n\n{ner_output}"
    
    llm_output = "LLM Analysis Skipped"
    chat_history = []
    
    # 2. Deep Analysis (LLM) - Optional
    if use_llm:
        # Update model name if changed
        llm_classifier.model_name = model_name
        
        # Pass entities to LLM for better context awareness
        analysis = llm_classifier.analyze_email(text, entities)
        
        # Format the output nicely
        if analysis.get("classification") == "Error":
            llm_output = f"Error: {analysis.get('reasoning')}"
            chat_history.append({"role": "assistant", "content": llm_output})
        else:
            llm_output = (
                f"Decision: {analysis.get('classification')}\n"
                f"Confidence: {analysis.get('confidence')}\n"
                f"Reasoning: {analysis.get('reasoning')}"
            )
            
            # Initialize chat history for follow-up
            chat_history = [
                {"role": "system", "content": "You are an expert cybersecurity analyst explaining your previous decision."},
                {"role": "user", "content": f"Analyze this email: {text}"},
                {"role": "assistant", "content": f"I have analyzed the email. My decision is {analysis.get('classification')} because {analysis.get('reasoning')}"}
            ]
            
    return nb_final_output, llm_output, chat_history

def chat_response(message, history, model_name, chat_context, email_content):
    llm_classifier.model_name = model_name
    
    messages = []
    
    # 1. Establish Context (System + Email + Initial Analysis)
    if chat_context:
        # Best case: We have the full context from the analysis step
        messages = list(chat_context)
    elif email_content:
        # Fallback: Reconstruct context from the text box
        messages.append({"role": "system", "content": "You are an expert cybersecurity analyst."})
        messages.append({"role": "user", "content": f"Analyze this email: {email_content}"})
    else:
        # Worst case: No context. Just a system prompt.
        messages.append({"role": "system", "content": "You are an expert cybersecurity analyst."})

    # 2. Append Conversation History
    # Handle both 'messages' (list of dicts) and 'tuples' (list of lists) formats
    if history and isinstance(history[0], dict):
        # Messages format (New Gradio)
        start_index = 0
        if chat_context:
            # Avoid duplicating the initial analysis if it's already in context
            if (chat_context[-1].get('content') == history[0].get('content')):
                start_index = 1
        for i in range(start_index, len(history)):
            messages.append(history[i])
    else:
        # Tuples format (Legacy)
        has_initial_response = (len(messages) >= 3 and messages[2]['role'] == 'assistant')
        for user_msg, bot_msg in history:
            if user_msg is None:
                if not has_initial_response:
                    # Ensure content is a string to prevent 400 errors
                    messages.append({"role": "assistant", "content": str(bot_msg)})
                    has_initial_response = True
            else:
                messages.append({"role": "user", "content": str(user_msg)})
                messages.append({"role": "assistant", "content": str(bot_msg)})
    
    messages.append({"role": "user", "content": message})
    
    response = llm_classifier.chat(messages)
    return response

def load_diagnostics():
    return nb_classifier.get_diagnostics()

def load_monitoring():
    top_words, wc_img, routing_df, entity_stats, rules_df = nb_classifier.get_global_stats()
    if top_words is None:
        # Return empty/placeholder values if model isn't trained
        return {}, None, pd.DataFrame({"Status": ["Model not trained"]}), {}, pd.DataFrame()
    return top_words, wc_img, routing_df, entity_stats, rules_df

def use_example(evt: gr.SelectData):
    # Returns the text of the cell clicked in the dataframe
    return evt.value

def select_routing_email(df, evt: gr.SelectData):
    # evt.index is [row, col]
    row_idx = evt.index[0]
    # Get text from first column (Email Snippet)
    text = df.iloc[row_idx, 0]
    return text, gr.Tabs(selected="tab_analysis")

def main():
    with gr.Blocks(title="Spam Mail Identifier") as iface:
        gr.Markdown("# Hybrid Spam Mail Identifier")
        gr.Markdown("Compare traditional Machine Learning (Naive Bayes) with a Local LLM.")
        
        # State to hold chat history for the LLM context
        chat_state = gr.State([])

        with gr.Tabs() as app_tabs:
            # TAB 1: Main Analysis Interface
            with gr.TabItem("Analyze Email", id="tab_analysis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_text = gr.Textbox(
                            lines=10, 
                            placeholder="Enter email content here...", 
                            label="Email Content"
                        )
                        
                        with gr.Row():
                            use_llm_checkbox = gr.Checkbox(label="Use Local LLM", value=True)
                            model_dropdown = gr.Dropdown(
                                choices=["llama3.1","llama3.2", "mistral", "phi3", "gemma3:1b", "gemma3:4b"],
                                value="gemma3:4b",
                                label="Ollama Model"
                            )
                        
                        submit_btn = gr.Button("Analyze Email", variant="primary")
                        nb_output = gr.Textbox(label="Fast Model (Naive Bayes) & NER", lines=5)
                        llm_output = gr.Textbox(label="Deep Analysis (Local LLM)", lines=5)

                    with gr.Column(scale=1):
                        gr.Markdown("### Ask the LLM 'Why?'")
                        chatbot = gr.ChatInterface(
                            fn=chat_response,
                            additional_inputs=[model_dropdown, chat_state, input_text],
                            title="Investigator Chat",
                            description="Ask follow-up questions about the analysis.",
                        )
                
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
                # When analyze is clicked, we update the text outputs AND the hidden chat state
                submit_btn.click(
                    fn=classify_email,
                    inputs=[input_text, model_dropdown, use_llm_checkbox],
                    outputs=[nb_output, llm_output, chat_state]
                ).then(
                    # Then we inject the initial analysis into the chatbot history
                    fn=lambda x: [{"role": "assistant", "content": x[-1]['content']}] if x else [],
                    inputs=[chat_state],
                    outputs=[chatbot.chatbot]
                )

            # TAB 2: Diagnostics & Hard Examples
            with gr.TabItem("Model Diagnostics"):
                gr.Markdown("### Performance on Test Set")
                refresh_btn = gr.Button("Refresh Diagnostics")
                stats_output = gr.Textbox(label="Confusion Matrix & Stats", lines=8)
                
                with gr.Row():
                    fp_output = gr.Dataframe(
                        label="False Positives (Ham marked as Spam) - Click text to test", 
                        headers=["text"], 
                        interactive=False,
                        wrap=True
                    )
                    fn_output = gr.Dataframe(
                        label="False Negatives (Spam marked as Ham) - Click text to test", 
                        headers=["text"], 
                        interactive=False,
                        wrap=True
                    )
                
                # Load diagnostics on click
                refresh_btn.click(fn=load_diagnostics, inputs=None, outputs=[stats_output, fp_output, fn_output])
                
                # Allow clicking a row to copy text to the main input
                fp_output.select(fn=use_example, inputs=None, outputs=input_text)
                fn_output.select(fn=use_example, inputs=None, outputs=input_text)

            # TAB 3: Monitoring & Insights
            with gr.TabItem("Monitoring & Insights", id="tab_monitoring"):
                gr.Markdown("### Global Dataset Insights & Routing")
                monitor_btn = gr.Button("Generate Insights", variant="primary")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Most Common Tokens (Top 50)")
                        freq_output = gr.Label(label="Token Frequency", num_top_classes=50)
                    
                    with gr.Column():
                        gr.Markdown("#### Named Entity Distribution (Sampled)")
                        entity_stats_output = gr.Label(label="Entity Types Found")

                gr.Markdown("#### Word Cloud")
                wc_output = gr.Image(label="Word Cloud")
                
                gr.Markdown("#### Ham Email Routing Criteria")
                rules_output = gr.Dataframe(label="Routing Rules", interactive=False, wrap=True)
                
                gr.Markdown("#### Routed Emails (Click to Analyze)")
                routing_output = gr.Dataframe(headers=["Email Snippet", "Suggested Department"], wrap=True)
                
                monitor_btn.click(
                    fn=load_monitoring,
                    inputs=None,
                    outputs=[freq_output, wc_output, routing_output, entity_stats_output, rules_output]
                )
                
                # When clicking a routed email, switch to analysis tab and populate text
                routing_output.select(
                    fn=select_routing_email,
                    inputs=[routing_output],
                    outputs=[input_text, app_tabs]
                )

    iface.launch()

if __name__ == '__main__':
    main()
